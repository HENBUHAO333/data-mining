import json
import os
from pathlib import Path

import cv2
import numpy as np
import pycocotools.mask as mask_util
import torch
from pycocotools import mask as maskUtils
from tqdm import tqdm

from evaltools.prompt_const import (
    DETAILED_QUESTIONS,
    DETAILED_QUESTIONS_NO_MASK,
    DETAILED_QUESTIONS_NO_MASK_FINISH,
    REFINE_PROMPT,
    # LOCATE_PROMPT,
)
from evaltools.utils import AverageMeter, Summary, intersectionAndUnionGPU
from evaltools.run_journal import RunJournal, atomic_json, file_hash, sample_hash
from evaltools.prm_k1_runtime import parse_qwen_click, run_k1, selected_mask_from_record
from evaltools.eval_result_iou import _parse_model_iou
from evaltools.visual_utils import (
    visualize_mask_and_point,
    # overlay_points,
    # overlay_boxes
    visualize_mask_and_pointlist,
)
from third_party.SimpleClick.isegm.inference.clicker import (
    Click,
    Clicker,
    Clicker_sampler,
)
from evaltools.prompt_const import get_init_inputs


def convert_mask_to_coco_format(mask):
    # convert gt_mask to coco format
    print("converting mask to coco format")
    if isinstance(mask, torch.Tensor):
        print("mask is tensor")
        mask = mask.cpu().numpy()
    # check mask shape
    if mask.ndim == 3:
        mask = mask[0]
    mask = mask.astype(np.uint8)
    mask = mask_util.encode(np.array(mask, order="F"))
    if isinstance(mask, list):
        mask = mask_util.merge(mask)
    if isinstance(mask, dict):
        mask = {"counts": mask["counts"].decode("utf-8"), "size": mask["size"]}
    return mask


class REFCOCOG_EVAL:
    def __init__(self, groundingmodel, segmodel, args):
        self.begin_str = "<image>\nThis provides an overview of the picture.\n"
        self.groundingmodel = groundingmodel
        self.segmodel = segmodel
        self.args = args
        self.workspace = os.environ.get("VIS_DIR", os.getcwd())
        self.image_processor = (
            self.groundingmodel.image_processor
            if hasattr(self.groundingmodel, "image_processor")
            else None
        )
        self.tokenizer = (
            self.groundingmodel.tokenizer
            if hasattr(self.groundingmodel, "tokenizer")
            else None
        )
        self.visualize = args.visualize

    def process_mask(self, masks):
        # NxHxW -> Nx512x512
        masks = masks.float()
        masks = torch.nn.functional.interpolate(
            masks.unsqueeze(0), size=(512, 512), mode="bilinear", align_corners=False
        ).squeeze(0)
        return masks

    def set_dataset_name(self, ann_file):
        if "refclef" in ann_file:
            self.dataset_name = "refclef"
        elif "refcoco+" in ann_file:
            self.dataset_name = "refcoco+"
        elif "refcocog" in ann_file:
            self.dataset_name = "refcocog"
        elif "refcoco" in ann_file:
            self.dataset_name = "refcoco"
        elif "VOC" in ann_file:
            self.dataset_name = "pascal_voc"
        elif "LVIS" in ann_file:
            self.dataset_name = "lvis"
        elif "Reason" in ann_file:
            self.dataset_name = "reasonseg"
        elif "FSS" in ann_file:
            self.dataset_name = "fss"
        elif "P3M" in ann_file:
            self.dataset_name = "p3m"
        elif "OCHUMAN" in ann_file:
            self.dataset_name = "ochuman"
        else:
            # raise ValueError(f'Unknown dataset name in {ann_file}')
            self.dataset_name = ann_file.split("/")[-1].split(".")[0].split("_")[0]

    def get_image_path(self, image_id, dataset_name):
        if dataset_name == "refclef":
            return f"saiapr_tc-12/{str(image_id // 1000).zfill(2)}/images/{str(image_id)}.jpg"
        elif (
            dataset_name == "refcoco"
            or dataset_name == "refcoco+"
            or dataset_name == "refcocog"
        ):
            return f"mscoco/images/train2014/COCO_train2014_000000{str(image_id).zfill(6)}.jpg"
        else:
            raise ValueError(f"Unknown dataset name {dataset_name}")

    def load_annotations(self, ann_file):
        data_infos = []
        ann_list = json.load(open(ann_file))
        ann_data = ann_list["data"]
        self.set_dataset_name(ann_file)
        print(f"loading {ann_file}..., dataset name: {self.dataset_name}")
        n_skipped_png = 0
        n_unknown_caption = 0
        for img_info in ann_data:
            # 必须保证image_name是连续的
            image_name = img_info["image_name"]
            if isinstance(image_name, str):
                if ".png" in image_name:
                    n_skipped_png += 1
                    continue
            if isinstance(image_name, str):
                if "." not in image_name:
                    image_name += ".jpg"
            else:
                image_name = self.get_image_path(image_name, self.dataset_name)
            img_path = os.path.join(self.root_path, image_name)
            height = img_info["height"]
            width = img_info["width"]
            gt_info = img_info["gt_ann"]
            captions = gt_info["caption"]
            if captions[0] == "Unknown":
                n_unknown_caption += 1
                captions = [image_name[:-6]]
            if not isinstance(captions, list):
                caption = [captions]
            else:
                caption = captions
            for i in range(len(caption)):
                gt_mask = gt_info["segmentation"]

                qa_s = []
                question = (
                    DETAILED_QUESTIONS[0]
                    if self.args.use_mask_module
                    else DETAILED_QUESTIONS_NO_MASK[0]
                )
                if self.args.finish_action:
                    question = DETAILED_QUESTIONS_NO_MASK_FINISH[0]
                if self.args.predict_mode == "refine":
                    question = REFINE_PROMPT[0]
                question = question.replace("<region>", "<mask><pos>")
                # question = question.replace('<description>', caption)
                qa_s.append({"from": "human", "value": self.begin_str + question})
                data_infos.append(
                    dict(
                        img_path=img_path,
                        masks=None,
                        height=height,
                        width=width,
                        qas=qa_s,
                        caption=[caption[i]],
                        coor=None,
                        relative_coor=None,
                        is_positive=None,
                        click_id=0,
                        gt_mask=gt_mask,
                    )
                )

        print(
            f"annotation records: {len(ann_data)}, skipped (png): {n_skipped_png}, "
            f"unknown-caption records: {n_unknown_caption}, expanded expression samples: {len(data_infos)}"
        )
        return data_infos

    def annToMask(self, mask_ann, h, w):
        if mask_ann is None:
            return np.zeros((h, w), dtype=np.uint8)

        if isinstance(mask_ann, list):
            rles = maskUtils.frPyObjects(mask_ann, h, w)
            rle = maskUtils.merge(rles)
        elif isinstance(mask_ann["counts"], list):
            # uncompressed RLE
            rle = maskUtils.frPyObjects(mask_ann, h, w)
        else:
            # rle
            rle = mask_ann
        mask = maskUtils.decode(rle)
        return mask

    def forward(
        self,
        root_path,
        ann_file,
    ):
        # initialize_distributed()
        self.captions_all = []
        self.gt_all = {}
        self.gt_all["images"] = []
        self.gt_all["annotations"] = []
        self.root_path = root_path
        self.coco = self.load_annotations(ann_file)
        self.ann_file = ann_file
        max_length = getattr(self.args, "max_samples", None)
        if max_length is None:
            max_length = len(self.coco)
        if max_length <= 0:
            raise ValueError("max_samples must be greater than zero")
        print(
            f"evaluating {min(max_length, len(self.coco))} / {len(self.coco)} expanded samples"
        )
        # A resumed run must retain the same sample limit, model, data, code
        # and inference options. Existing results are never silently overwritten.
        journal_dir = Path(self.workspace) / "sample_journal"
        resume = getattr(self.args, "resume", False)
        if not resume and not (journal_dir / "manifest.json").exists():
            if any(Path(self.workspace).glob("*_newresults_*.json")):
                raise RuntimeError("Existing predictions found; choose a new output directory")
        import transformers
        model_dir = Path(self.args.model)
        repo_root = Path(__file__).resolve().parent.parent
        code_files = [Path(__file__), Path(__file__).with_name("run_journal.py"),
                      Path(__file__).with_name("model_loader.py"),
                      Path(__file__).with_name("config.py"),
                      repo_root / "third_party/SimpleClick/isegm/inference/utils.py",
                      model_dir / "tokenization_qwen.py",
                      model_dir / "modeling_qwen.py", model_dir / "visual.py",
                      model_dir / "config.json", model_dir / "generation_config.json",
                      model_dir / "model.safetensors.index.json"]
        if getattr(self.args, "prm_k1", False):
            code_files.extend([Path(__file__).with_name("prm_k1.py"),
                               Path(__file__).with_name("prm_k1_runtime.py"),
                               Path(__file__).with_name("eval_result_iou.py"),
                               Path(__file__).with_name("prompt_const.py"),
                               Path(__file__).with_name("visual_utils.py"),
                               Path(__file__).with_name("utils.py"),
                               repo_root / "third_party/SimpleClick/isegm/inference/clicker.py",
                               repo_root / "third_party/SimpleClick/isegm/inference/predictors/base.py"])
        shards = sorted(model_dir.glob("model-*-of-*.safetensors"))
        if not shards:
            raise RuntimeError("No model safetensors shards found")
        identity = {
            "version": 1,
            "annotation_sha256": file_hash(ann_file),
            "annotation_sample_count": len(self.coco),
            "args": {k: str(v) for k, v in sorted(vars(self.args).items())
                     if k != "resume"},
            "code_sha256": {str(p): file_hash(p) for p in code_files},
            "checkpoint_sha256": file_hash(self.args.checkpoint),
            "model_shards": {p.name: {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                             for p in shards},
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "numpy": np.__version__, "cuda": torch.version.cuda},
        }
        journal = RunJournal(journal_dir, identity, resume=resume)
        try:
            resumed_count = 0
            id = 0
            trackers = {
                "intersection": AverageMeter("Intersec", ":6.3f", Summary.SUM),
                "union": AverageMeter("Union", ":6.3f", Summary.SUM),
                "gIoU": AverageMeter("gIoU", ":6.3f", Summary.SUM),
            }
            previous_image_name = ""
            # record per image result to a csv
            import csv

            with open(
                f"{self.workspace}/{self.dataset_name}_{self.args.n_clicks}_{self.args.seg_model}_{self.args.grounding_model}_radius{self.args.undo_radius}_gridsample{self.args.use_grid_sample}_use_pmask_{self.args.use_previous_mask}_{self.visualize}use_gt_box{self.args.use_gt_box}.csv",
                "w",
            ) as fw:
                writer = csv.writer(fw)
                writer.writerow(["image_name", "mask_idx", "iou", "caption"])

                for sample_index, data in enumerate(tqdm(self.coco[:max_length])):
                    # reform the data to fit the forward_single function
                
                    if data["img_path"] != previous_image_name:
                        # a new image
                        if previous_image_name != "":
                            # compute the and update IOU
                            gt_mask_list = torch.stack(gt_mask_list).squeeze(1)
                            pred_mask_list = torch.stack(pred_mask_list).squeeze(1)

                            intersection, union, accuracy_iou = 0.0, 0.0, 0.0
                            for target, prediction, caption_, mask_idx in zip(
                                gt_mask_list,
                                pred_mask_list,
                                caption_list,
                                range(len(gt_mask_list)),
                            ):
                                intersect, union_, _ = intersectionAndUnionGPU(
                                    prediction.contiguous().clone().float(),
                                    target.contiguous().float(),
                                    2,
                                    ignore_index=255,
                                )
                                intersection += intersect
                                union += union_
                                accuracy_iou += intersect / (union_ + 1e-5)
                                # handles no-object targets
                                accuracy_iou[union_ == 0] += 1.0
                                writer.writerow(
                                    [
                                        previous_image_name.split("/")[-1],
                                        mask_idx,
                                        (intersect / (union_ + 1e-5))[-1].item(),
                                        caption_,
                                    ]
                                )
                            intersection, union = (
                                intersection.cpu().numpy(),
                                union.cpu().numpy(),
                            )
                            accuracy_iou = accuracy_iou.cpu().numpy() / len(gt_mask_list)
                            writer.writerow(
                                [
                                    previous_image_name.split("/")[-1],
                                    -1,
                                    accuracy_iou[-1].item(),
                                    "",
                                ]
                            )
                            trackers["intersection"].update(intersection)
                            trackers["union"].update(union)
                            trackers["gIoU"].update(accuracy_iou, n=len(gt_mask_list))
                            if self.visualize:
                                self.dataset_name = self.ann_file.split("/")[-1].split(".")[
                                    0
                                ]
                                img_name = previous_image_name.split("/")[-1]

                                ori_image_path = previous_image_name
                                ori_image = cv2.imread(ori_image_path)
                                ori_image = cv2.cvtColor(ori_image, cv2.COLOR_BGR2RGB)
                                for i in range(len(pred_mask_list)):
                                    path = f"{self.workspace}/visualize_{self.args.grounding_model}_radius{self.args.undo_radius}_{self.args.use_grid_sample}_{self.args.seg_model}_{self.args.vis_suffix}/segact/{self.dataset_name}_final/{img_name.replace('.', f'_caption{i}_pred.')}"
                                    pred_mask = pred_mask_list[i]
                                    gt_mask = gt_mask_list[i]
                                    caption = caption_list[i]
                                    visualize_mask_and_point(
                                        ori_image, pred_mask, None, path, True, caption
                                    )
                                    visualize_mask_and_point(
                                        ori_image,
                                        gt_mask,
                                        None,
                                        path.replace("pred", "gt"),
                                        True,
                                        caption,
                                    )
                                    txt_path = (
                                        path.replace(".jpg", ".txt")
                                        .replace(".png", ".txt")
                                        .replace(".jpeg", ".txt")
                                    )
                                    with open(txt_path, "w") as f:
                                        f.write("caption: " + caption)
                                        f.write("iou: " + str(accuracy_iou))

                        pred_mask_list = []
                        gt_mask_list = []
                        caption_list = []
                        previous_image_name = data["img_path"]

                    data["annotation"] = [
                        {
                            "segmentation": data["masks"],
                            "id": id,
                            "click_id": data["click_id"],
                        }
                    ]
                    fingerprint = sample_hash(data)
                    sample_record = journal.load(sample_index, fingerprint)
                    if sample_record is None:
                        pred_mask, sample_record = self.forward_single(data)
                        if getattr(self.args, "prm_k1", False):
                            stored = selected_mask_from_record(sample_record, require_prm=True)
                            decoded = self.annToMask(stored, data["height"], data["width"])
                            if not np.array_equal(decoded, pred_mask.detach().cpu().numpy().squeeze(0)):
                                raise RuntimeError("K=1 selected mask does not match checkpoint data")
                            if sample_record["prm_k1"]["selected_state"] == 0 and np.any(decoded):
                                raise RuntimeError("K=1 initial state must be empty")
                        journal.commit(sample_index, fingerprint, sample_record)
                    else:
                        resumed_count += 1
                        selected = selected_mask_from_record(
                            sample_record, require_prm=getattr(self.args, "prm_k1", False))
                        pred_mask = torch.from_numpy(self.annToMask(selected, data["height"], data["width"])).unsqueeze(0)
                        if (getattr(self.args, "prm_k1", False)
                                and sample_record["prm_k1"]["selected_state"] == 0
                                and torch.any(pred_mask)):
                            raise RuntimeError("K=1 checkpoint initial state must be empty")
                    self.captions_all.append(sample_record)

                    gt_mask = self.annToMask(data["gt_mask"], data["height"], data["width"])
                    gt_mask = torch.from_numpy(gt_mask).unsqueeze(
                        0
                    )  # DEBUG: convert_mask_to_coco_format(gt_mask[0])
                    gt_mask_list.append(gt_mask)
                    pred_mask_list.append(pred_mask)
                    caption_list.append(data["caption"][0])

                    id += 1

                # record the last image
                gt_mask_list = torch.stack(gt_mask_list).squeeze(1)
                pred_mask_list = torch.stack(pred_mask_list).squeeze(1)

                intersection, union, accuracy_iou = 0.0, 0.0, 0.0
                for target, prediction, caption_, mask_idx in zip(
                    gt_mask_list, pred_mask_list, caption_list, range(len(gt_mask_list))
                ):
                    intersect, union_, _ = intersectionAndUnionGPU(
                        prediction.contiguous().clone().float(),
                        target.contiguous().float(),
                        2,
                        ignore_index=255,
                    )
                    intersection += intersect
                    union += union_
                    accuracy_iou += intersect / (union_ + 1e-5)
                    # handles no-object targets
                    accuracy_iou[union_ == 0] += 1.0
                    writer.writerow(
                        [
                            previous_image_name.split("/")[-1],
                            mask_idx,
                            (intersect / (union_ + 1e-5))[-1].item(),
                            caption_,
                        ]
                    )
                intersection, union = intersection.cpu().numpy(), union.cpu().numpy()
                accuracy_iou = accuracy_iou.cpu().numpy() / len(gt_mask_list)
                writer.writerow(
                    [previous_image_name.split("/")[-1], -1, accuracy_iou[-1].item(), ""]
                )
                trackers["intersection"].update(intersection)
                trackers["union"].update(union)
                trackers["gIoU"].update(accuracy_iou, n=len(gt_mask_list))
                if self.visualize:
                    self.dataset_name = self.ann_file.split("/")[-1].split(".")[0]
                    img_name = previous_image_name.split("/")[-1]

                    ori_image_path = previous_image_name
                    ori_image = cv2.imread(ori_image_path)
                    ori_image = cv2.cvtColor(ori_image, cv2.COLOR_BGR2RGB)
                    for i in range(len(pred_mask_list)):
                        path = f"{self.workspace}/visualize_{self.args.grounding_model}_radius{self.args.undo_radius}_{self.args.use_grid_sample}_{self.args.seg_model}_{self.args.vis_suffix}/segact/{self.dataset_name}_final/{img_name.replace('.', f'_caption{i}_pred.')}"
                        pred_mask = pred_mask_list[i]
                        gt_mask = gt_mask_list[i]
                        caption = caption_list[i]
                        visualize_mask_and_point(
                            ori_image, pred_mask, None, path, True, caption
                        )
                        visualize_mask_and_point(
                            ori_image,
                            gt_mask,
                            None,
                            path.replace("pred", "gt"),
                            True,
                            caption,
                        )
                        txt_path = (
                            path.replace(".jpg", ".txt")
                            .replace(".png", ".txt")
                            .replace(".jpeg", ".txt")
                        )
                        with open(txt_path, "w") as f:
                            f.write("caption: " + caption)
                            f.write("iou: " + str(accuracy_iou))

            # save record
            self.dataset_name = self.ann_file.split("/")[-1].split(".")[0]
            json_save_path = f"{self.workspace}/{self.dataset_name}_newresults_{self.args.n_clicks}_{self.args.seg_model}_{self.args.grounding_model}_radius{self.args.undo_radius}use_gt_box{self.args.use_gt_box}.json"
            atomic_json(json_save_path, self.captions_all)
            print(f"Journal: {len(self.captions_all)} samples, {resumed_count} restored")
        finally:
            journal.close()

        for meter in trackers.values():
            meter.all_reduce()

        iou_per_class = trackers["intersection"].sum / (trackers["union"].sum + 1e-10)
        class_iou = iou_per_class[1]
        global_iou = trackers["gIoU"].avg[1]

        print(class_iou, global_iou)
        self.dataset_name = self.ann_file.split("/")[-1].split(".")[0]
        self.segmodel_name = self.args.checkpoint.split("/")[-1].split(".")[0]
        with open(
            f"{self.workspace}/{self.dataset_name}_{self.args.n_clicks}_{self.segmodel_name}_{self.args.seg_model}_{self.args.grounding_model}_radius{self.args.undo_radius}_gridsample{self.args.use_grid_sample}_use_pmask_{self.args.use_previous_mask}_use_gt_box{self.args.use_gt_box}.txt",
            "w",
        ) as f:
            f.write(f"class_iou: {class_iou}, global_iou: {global_iou}")

    def image_process_from_simpleclick(self, img_path):
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

    def update_pred_list(
        self, inputs, click_id, gt_box, previous_mask, clicks, outputs=None
    ):
        click_info_dict = {}
        click_info_dict["click_id"] = click_id
        click_info_dict["clicks"] = clicks
        click_info_dict["used_box"] = gt_box
        click_info_dict["mask"] = convert_mask_to_coco_format(previous_mask)
        click_info_dict["outputs"] = outputs
        inputs["pred_list"].append(click_info_dict)
        return inputs

    def forward_single_prm_k1(self, inputs):
        """Experimental K=1 integration; decisions never receive ground truth."""
        if (self.args.seg_model != "simple_click" or self.args.grounding_model != "qwen-full"
                or self.args.use_gt_box or self.args.only_use_gt_box or self.args.use_last_box
                or self.args.use_mask_module or self.args.visualize or self.args.finish_action
                or self.args.use_grid_sample or self.args.predict_mode != "together"):
            raise ValueError("Unsupported K=1 configuration; see --prm-k1 help")
        height, width = inputs["height"], inputs["width"]
        if inputs.get("masks") is not None:
            raise ValueError("K=1 currently requires an empty initial mask")
        initial = torch.from_numpy(self.annToMask(None, height, width)).unsqueeze(0)
        image_path = inputs["img_path"]
        # Restrict prompt inputs so the model adapter cannot use gt_mask.
        prompt_inputs = {"img_path": image_path, "caption": list(inputs["caption"])}
        grounding = self.groundingmodel
        segmenter = self.segmodel
        image = segmenter.image_process(img_path=image_path)
        segmenter.set_input_image(image)
        clicker = Clicker()
        logits = None

        def generate(mask):
            prompt, conv = grounding.build_prompt(prompt_inputs, None)
            return grounding.generate_response(prompt, image_path, mask, conv)

        def apply_action(action):
            nonlocal logits
            clicker.add_click(Click(is_positive=action["is_positive"],
                                    coords=tuple(action["coords"])), self.args.undo_radius)
            predicted = segmenter.get_prediction(clicker, box=None,
                                                  mask=logits if self.args.use_previous_mask else None)
            if isinstance(predicted, tuple):
                predicted, logits = predicted
            predicted = np.asarray(predicted)
            if predicted.shape != (height, width):
                raise ValueError(f"SimpleClick returned mask shape {predicted.shape}; expected {(height, width)}")
            return torch.from_numpy(predicted.copy()).to(torch.uint8).unsqueeze(0)

        with torch.no_grad():
            selected, steps, metadata = run_k1(
                initial, generate=generate,
                parse_score=lambda raw: _parse_model_iou({"outputs": raw}),
                parse_action=lambda raw: parse_qwen_click(raw, height, width),
                apply_action=apply_action,
                copy_mask=lambda mask: mask.detach().cpu().clone(),
                encode_mask=convert_mask_to_coco_format,
                max_clicks=self.args.n_clicks, patience=self.args.prm_k1_patience,
                min_delta=self.args.prm_k1_min_delta, min_clicks=self.args.prm_k1_min_clicks)
        inputs["pred_list"] = steps
        inputs["prm_k1"] = metadata
        return selected, inputs

    def forward_single(self, inputs):
        if getattr(self.args, "prm_k1", False):
            return self.forward_single_prm_k1(inputs)
        img_path = inputs["img_path"]
        height = inputs["height"]
        width = inputs["width"]
        annotations = inputs["annotation"]
        gt_mask = inputs["gt_mask"]
        # Initialize models
        segmentation_model = self.segmodel
        grounding_model = self.groundingmodel
        last_source = dict()
        inputs["pred_list"] = []
        # Process image
        simple_click_image = segmentation_model.image_process(img_path=img_path)

        with torch.no_grad():
            segmentation_model.set_input_image(simple_click_image)

            clicker = Clicker()
            previous_mask = None
            points = None
            pred_logits = None

            for i in range(self.args.n_clicks):
                ann = annotations[0]
                id = ann["id"]
                if i == 0:
                    mask_r = ann["segmentation"]
                    mask = self.annToMask(mask_r, height, width)
                    mask = torch.from_numpy(mask).unsqueeze(0)  # 1xHxW, uint8
                    click_id = ann["click_id"]
                    last_pred_logits = None
                    gt_box2 = None
                    last_ref_box_str = None
                    if self.args.only_use_gt_box or self.args.use_gt_box:
                        gt_box = maskUtils.toBbox(gt_mask)  # x,y,w,h
                        gt_box = [
                            gt_box[0],
                            gt_box[1],
                            gt_box[0] + gt_box[2],
                            gt_box[1] + gt_box[3],
                        ]  # x1,y1,x2,y2
                        pred_mask = segmentation_model.get_prediction(
                            clicker=None, box=gt_box
                        )
                        if isinstance(pred_mask, tuple):
                            pred_mask, pred_logits = pred_mask
                        previous_mask = (
                            torch.from_numpy(pred_mask).to(torch.uint8).unsqueeze(0)
                        )
                        inputs = self.update_pred_list(
                            inputs, click_id, gt_box, previous_mask, []
                        )
                        if self.args.only_use_gt_box:
                            return previous_mask, inputs
                        else:
                            gt_box2 = gt_box
                            if self.args.use_previous_mask:
                                last_pred_logits = pred_logits
                            continue
                else:
                    mask = previous_mask
                    click_id = i


                prompt, conv = grounding_model.build_prompt(
                    inputs, last_ref_box_str
                )
                outputs = grounding_model.generate_response(
                    prompt, img_path, mask, conv
                )
                if last_ref_box_str is not None:
                    outputs = last_ref_box_str + outputs
                print(f"outputs: {outputs}")
                if self.args.use_last_box:
                    # '<ref>person bottom left</ref><box>(68,308),(255,986)</box> Positive point: (679, 186)'
                    last_box_str = outputs.split("<box>")[-1].split("</box>")[0]
                    last_ref_str = outputs.split("<ref>")[-1].split("</ref>")[0]
                    last_ref_box_str = (
                        f"<ref>{last_ref_str}</ref><box>{last_box_str}</box>"
                    )

                inputs["outputs"] = outputs

                if "box" in self.args.grounding_model:
                    is_positive, points, gt_box = grounding_model.process_response(
                        outputs
                    )
                    scale = 999
                    # gt_box = [gt_box[0]/999, gt_box[1]/999, gt_box[2]/999, gt_box[3]/999]'
                    gt_box = [
                        gt_box[0] / scale,
                        gt_box[1] / scale,
                        gt_box[2] / scale,
                        gt_box[3] / scale,
                    ]
                    # convert relative coor to absolute coor
                    gt_box2 = [
                        int(gt_box[0] * width),
                        int(gt_box[1] * height),
                        int(gt_box[2] * width),
                        int(gt_box[3] * height),
                    ]
                else:
                    is_positive, points = grounding_model.process_response(outputs)


                if is_positive is None:
                    # Handle finish action or invalid output
                    if self.visualize:
                        self.dataset_name = self.ann_file.split("/")[-1].split(".")[0]
                        img_name = img_path.split("/")[-1]
                        path = f"{self.workspace}/visualize_{self.args.grounding_model}_radius{self.args.undo_radius}_{self.args.use_grid_sample}_{self.args.seg_model}_{self.args.vis_suffix}/segact/{self.dataset_name}_trace/{img_name.replace('.', f'_{id}_{click_id}.')}"
                        if not os.path.exists(os.path.dirname(path)):
                            os.makedirs(os.path.dirname(path))
                        if self.args.finish_action and "Finish" in outputs:
                            path = path.replace(".", "finish.")
                        else:
                            path = path.replace(".", "invalid.")
                        # image = torchshow.visualization.auto_unnormalize_image(image)
                        image = cv2.imread(img_path)
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                        txt_path = (
                            path.replace(".jpg", ".txt")
                            .replace(".png", ".txt")
                            .replace(".jpeg", ".txt")
                        )
                        with open(txt_path, "w") as f:
                            f.write("generated caption: " + outputs)
                            f.write("caption: " + inputs["caption"][0])
                            f.write("gt_coors: " + str(inputs["relative_coor"]))
                    if previous_mask is not None:
                        break
                    else:
                        previous_mask = mask
                        break


                # Update clicker and get new prediction
                abs_points = (round(points[0] * height), round(points[1] * width))

                click = Click(is_positive=is_positive, coords=abs_points)
                clicker.add_click(click, self.args.undo_radius)

                if self.args.use_previous_mask:
                    last_pred_logits = pred_logits
                pred_mask = segmentation_model.get_prediction(
                    clicker, box=gt_box2, mask=last_pred_logits
                )
                if isinstance(pred_mask, tuple):
                    pred_mask, pred_logits = pred_mask

                previous_mask = (
                    torch.from_numpy(pred_mask).to(torch.uint8).unsqueeze(0)
                )  # update the previous mask
                inputs = self.update_pred_list(
                    inputs,
                    click_id,
                    gt_box2,
                    previous_mask,
                    {"is_positive": is_positive, "coords": abs_points},
                    outputs,
                )
                # Visualization (optional)
                if self.visualize:
                    self.dataset_name = self.ann_file.split("/")[-1].split(".")[0]
                    img_name = img_path.split("/")[-1]
                    path = f"{self.workspace}/visualize_{self.args.grounding_model}_radius{self.args.undo_radius}_{self.args.use_grid_sample}_{self.args.seg_model}_{self.args.vis_suffix}/segact/{self.dataset_name}_trace/{img_name.replace('.', f'_{id}_{click_id}.')}"
                    image = cv2.imread(img_path)
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    visualize_mask_and_point(
                        image, previous_mask, points, path, is_positive, outputs
                    )
                    # try save point_list and box
                    try:
                        point_list = [
                            clicker.clicks_list[i].coords
                            for i in range(len(clicker.clicks_list))
                        ]
                        label_list = [
                            clicker.clicks_list[i].is_positive
                            for i in range(len(clicker.clicks_list))
                        ]
                        path = path.replace(".jpg", "_point.jpg")
                        visualize_mask_and_pointlist(
                            image,
                            previous_mask,
                            point_list,
                            path,
                            label_list,
                            outputs,
                            gt_box2,
                        )
                    except Exception as e:
                        pass
                    txt_path = (
                        path.replace(".jpg", ".txt")
                        .replace(".png", ".txt")
                        .replace(".jpeg", ".txt")
                    )
                    with open(txt_path, "w") as f:
                        f.write("generated caption: " + outputs)
                        f.write("caption: " + inputs["caption"][0])
                        f.write("gt_coors: " + str(inputs["relative_coor"]))

            return previous_mask, inputs
