import math

import numpy as np
import torch
from pycocotools import mask as coco_mask

from ..inference.postprocess import MIN_AREA, SUBMISSION_SIZE, connected_components, label_instances

DEFAULT_THRESHOLDS = (0.3, 0.5, 0.7, 0.8, 0.88, 0.93, 0.96, 0.98, 0.99)
IOU_THRESHOLD = 0.5


def threshold_grid(pos_weight=1.0, points=9, span=4.0) -> tuple[float, ...]:
    """
    Thresholds spaced evenly in logit space around the decision point the loss implies.

    Minimising ``-[w y log p + (1 - y) log(1 - p)]`` over one pixel puts the boundary
    at ``w / (w + 1)``, not at a half: a ``pos_weight`` of 20 asks to be thresholded at
    0.95. A grid that stops short of that never finds it, and the masks come out
    systematically too fat, which is the most expensive mistake available on structures
    eleven pixels thick.
    :param pos_weight: Weight positive pixels carry in the cross entropy term
    :param points: Number of thresholds in the grid
    :param span: Half width of the grid in logits, so the search still covers a model
        whose probabilities are not calibrated where the loss says they should be
    :return: Ascending tuple of thresholds
    """
    centre = math.log(max(float(pos_weight), 1e-6))
    return tuple(round(1.0 / (1.0 + math.exp(-(centre + offset))), 4) for offset in np.linspace(-span, span, points))


def grid_edges(best, searched) -> list[str]:
    """
    Name the settings whose winner sits at the boundary of what was searched.

    A winner on the edge of the grid is not a winner, it is the search running out of
    room, and whatever score lies outside stays invisible.
    :param best: Mapping of setting name to the winning value
    :param searched: Mapping of setting name to the values that were tried
    :return: Names of the settings that landed on a boundary
    """
    edges = []
    for name, value in best.items():
        values = sorted(searched.get(name, ()))
        if len(values) > 1 and value in (values[0], values[-1]):
            edges.append(name)
    return edges


def pairwise_counts(gt_labels, n_gt, pred_labels, n_pred) -> np.ndarray:
    """
    Pixels shared by every pair of annotated and predicted filaments.

    The pair counts come out of a single histogram over ``gt * (n_pred + 1) + pred``,
    so the cost follows the image rather than the number of instances; an early
    epoch that finds a thousand specks is no more expensive than a clean one.
    :param gt_labels: ``(H, W)`` labelled annotation
    :param n_gt: Number of annotated filaments
    :param pred_labels: ``(H, W)`` labelled prediction
    :param n_pred: Number of predicted filaments
    :return: ``(n_gt + 1, n_pred + 1)`` counts, row and column 0 being the background
    """
    pairs = gt_labels.astype(np.int64) * (n_pred + 1) + pred_labels
    return np.bincount(pairs.ravel(), minlength=(n_gt + 1) * (n_pred + 1)).reshape(n_gt + 1, n_pred + 1)


def overlaps_from_counts(counts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reduce a pair count histogram to overlaps and predicted areas.
    :param counts: ``(n_gt + 1, n_pred + 1)`` histogram from :func:`pairwise_counts`
    :return: Tuple of (``(n_gt, n_pred)`` IoU, ``(n_gt, n_pred)`` Dice, ``(n_pred,)`` predicted areas)
    """
    intersection = counts[1:, 1:].astype(np.float64)
    gt_areas = counts[1:].sum(axis=1, keepdims=True)
    pred_areas = counts[:, 1:].sum(axis=0, keepdims=True)
    union = gt_areas + pred_areas - intersection

    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    dice = np.divide(2 * intersection, gt_areas + pred_areas, out=np.zeros_like(intersection), where=union > 0)
    return iou, dice, pred_areas[0]


def overlap_matrices(gt_labels, n_gt, pred_labels, n_pred) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pairwise IoU and Dice between the filaments of one observation.

    :param gt_labels: ``(H, W)`` labelled annotation
    :param n_gt: Number of annotated filaments
    :param pred_labels: ``(H, W)`` labelled prediction
    :param n_pred: Number of predicted filaments
    :return: Tuple of two ``(n_gt, n_pred)`` tensors, IoU and Dice of every pair
    """
    iou, dice, _ = overlaps_from_counts(pairwise_counts(gt_labels, n_gt, pred_labels, n_pred))
    return torch.from_numpy(iou).float(), torch.from_numpy(dice).float()


def annotation_pixels(annotations, height=SUBMISSION_SIZE, width=SUBMISSION_SIZE) -> list[np.ndarray]:
    """
    The pixels of every annotated filament, filled the way the scored masks are.

    :param annotations: COCO annotations of one annotator record
    :param height: Height of the observation
    :param width: Width of the observation
    :return: One array of flat pixel indices per annotation
    """
    pixels = []
    for annotation in annotations:
        rle = coco_mask.merge(coco_mask.frPyObjects(annotation["segmentation"], height, width))
        pixels.append(np.flatnonzero(coco_mask.decode(rle)))
    return pixels


def instance_iou(gt_pixels, labels, n_labels) -> np.ndarray:
    """
    IoU of every annotated filament with every predicted one.

    :param gt_pixels: Flat pixel indices of each annotation, from :func:`annotation_pixels`
    :param labels: ``(H, W)`` predicted labels with 0 as background
    :param n_labels: Number of labels in ``labels``
    :return: ``(n_gt, n_labels)`` IoU matrix
    """
    flat = labels.ravel()
    pred_areas = np.bincount(flat, minlength=n_labels + 1)[1:]
    iou = np.zeros((len(gt_pixels), n_labels))
    for row, pixels in enumerate(gt_pixels):
        intersection = np.bincount(flat[pixels], minlength=n_labels + 1)[1:]
        iou[row] = intersection / np.maximum(len(pixels) + pred_areas - intersection, 1)
    return iou


def pq_counts(iou) -> tuple[float, int, int, int]:
    """
    The terms one observation adds to Panoptic Quality.
    :param iou: ``(n_gt, n_pred)`` IoU matrix
    :return: Tuple of (sum of matched IoU, true positives, false positives, false negatives)
    """
    hits = iou > IOU_THRESHOLD
    return (
        float(iou[hits].sum()),
        int(hits.sum()),
        int((~hits.any(axis=0)).sum()),
        int((~hits.any(axis=1)).sum()),
    )


def pq_from_counts(matched_iou, tp, fp, fn) -> float:
    """
    Panoptic Quality from summed :func:`pq_counts` terms.
    :param matched_iou: Sum of the IoU of the matched pairs
    :param tp: True positives
    :param fp: False positives
    :param fn: False negatives
    :return: Panoptic Quality in ``[0, 1]``, ``0`` when there is nothing to score
    """
    denominator = tp + 0.5 * fp + 0.5 * fn
    return float(matched_iou / denominator) if denominator else 0.0


def panoptic_quality(overlaps) -> float:
    """
    Reduce per-observation overlaps to a single score.
    :param overlaps: List of ``(n_gt, n_pred)`` IoU tensors, one per observation
    :return: Panoptic Quality in ``[0, 1]``, ``0`` when there is nothing to score
    """
    hit_ious: list[float] = []
    false_positives = 0
    false_negatives = 0

    for iou in overlaps:
        hits = iou > IOU_THRESHOLD
        hit_ious.extend(iou[hits].tolist())
        false_positives += int((~hits.any(dim=0)).sum())
        false_negatives += int((~hits.any(dim=1)).sum())

    denominator = len(hit_ious) + 0.5 * false_positives + 0.5 * false_negatives
    if denominator == 0:
        return 0.0
    return sum(hit_ious) / denominator


class PanopticQuality:
    """
    Running panoptic quality at several decision thresholds.

    Filaments are the only foreground class, so the instances are simply the
    connected components of the annotation and of the thresholded probability
    map. Predictions too small to be submitted are dropped here as well, so the
    threshold picked on validation is the one the submission is written with.
    """

    def __init__(self, thresholds=DEFAULT_THRESHOLDS):
        """
        :param thresholds: Probability thresholds to score the predictions at
        """
        self.thresholds = tuple(thresholds)
        self.overlaps: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        self.reset()

    @torch.no_grad()
    def update(self, logits, targets) -> None:
        """
        Accumulate one batch.
        :param logits: ``(B, 1, H, W)`` raw predictions
        :param targets: ``(B, 1, H, W)`` binary targets
        :return: None
        """
        probabilities = torch.sigmoid(logits.detach().float()).cpu().numpy()
        truth = targets.detach().cpu().numpy() > 0.5

        for probability, target in zip(probabilities[:, 0], truth[:, 0]):
            # the submission is written at 2048, so the area cut has to be scaled down with it
            min_area = MIN_AREA * probability.size / SUBMISSION_SIZE**2
            gt_labels, n_gt = connected_components(target)
            for index, threshold in enumerate(self.thresholds):
                pred_labels, n_pred = label_instances(probability, threshold, min_area=min_area)
                self.overlaps[index].append(overlap_matrices(gt_labels, n_gt, pred_labels, n_pred))

    def reset(self) -> None:
        """
        Drop the accumulated overlaps.
        :return: None
        """
        self.overlaps = [[] for _ in self.thresholds]

    def compute(self) -> dict:
        """
        Reduce the accumulated overlaps.
        :return: Dict with the per-threshold ``pq`` list, the best threshold and its
            score, and the ``overlaps`` of that threshold as ``(iou, dice)`` pairs
            for the distribution plots
        """
        scores = [panoptic_quality([iou for iou, _ in overlaps]) for overlaps in self.overlaps]
        best = max(range(len(scores)), key=scores.__getitem__)
        return {
            "thresholds": list(self.thresholds),
            "pq": scores,
            "best_threshold": self.thresholds[best],
            "best_pq": scores[best],
            "overlaps": self.overlaps[best],
        }
