# Ported from Megvii YOLOX (Apache-2.0) — https://github.com/Megvii-BaseDetection/YOLOX
# 来源：yolox/models/yolo_head.py 的 simota_matching（即经典版本的 dynamic_k_matching）
# 独立性改造：从 YOLOXHead 中抽出，不再依赖 head 实例状态（§4.1）。

import torch

__all__ = ["simota_matching"]


def simota_matching(cost, pair_wise_ious, gt_classes, num_gt, fg_mask):
    """SimOTA 动态匹配（每个 GT 分配 dynamic_k 个正样本）。

    Args:
        cost: (num_gt, num_in_boxes) 匹配代价，越小越好。
        pair_wise_ious: (num_gt, num_in_boxes) 预测框与 GT 的 IoU。
        gt_classes: (num_gt,) 该图 GT 类别。
        num_gt: GT 数。
        fg_mask: (total_num_anchors,) bool，候选 anchor 掩码；本函数会**原地**把它收缩为
            最终正样本掩码（与官方实现一致）。

    Returns:
        (num_fg, gt_matched_classes, pred_ious_this_matching, matched_gt_inds)
    """
    matching_matrix = torch.zeros_like(cost, dtype=torch.uint8)

    # dynamic_k：取 IoU 最高的前 10 个候选，用它们 IoU 之和（向下取整、至少 1）作为该 GT 的正样本数
    n_candidate_k = min(10, pair_wise_ious.size(1))
    topk_ious, _ = torch.topk(pair_wise_ious, n_candidate_k, dim=1)
    dynamic_ks = torch.clamp(topk_ious.sum(1).int(), min=1)
    for gt_idx in range(num_gt):
        _, pos_idx = torch.topk(cost[gt_idx], k=int(dynamic_ks[gt_idx].item()), largest=False)
        matching_matrix[gt_idx][pos_idx] = 1

    # 一个 anchor 被多个 GT 选中时，归给 cost 最小的那个
    anchor_matching_gt = matching_matrix.sum(0)
    if anchor_matching_gt.max() > 1:
        multiple_match_mask = anchor_matching_gt > 1
        _, cost_argmin = torch.min(cost[:, multiple_match_mask], dim=0)
        matching_matrix[:, multiple_match_mask] *= 0
        matching_matrix[cost_argmin, multiple_match_mask] = 1

    fg_mask_inboxes = anchor_matching_gt > 0
    num_fg = int(fg_mask_inboxes.sum().item())

    fg_mask[fg_mask.clone()] = fg_mask_inboxes

    matched_gt_inds = matching_matrix[:, fg_mask_inboxes].argmax(0)
    gt_matched_classes = gt_classes[matched_gt_inds]
    pred_ious_this_matching = (matching_matrix * pair_wise_ious).sum(0)[fg_mask_inboxes]
    return num_fg, gt_matched_classes, pred_ious_this_matching, matched_gt_inds
