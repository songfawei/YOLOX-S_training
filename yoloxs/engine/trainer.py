"""训练循环（开发文档 §4.3）。

顺序：build_model → 预训练 → EMA → SGD(nesterov, wd=5e-4) → 每 epoch 重建 loader
（sampler 按长宽比分桶并写入 batch 尺寸）→ warmup+cosine → 前向/反传/裁剪 → EMA →
定期评估（EMA 权重）→ best/last ckpt + metrics.csv + TensorBoard。
"""

import csv
import math
import shutil
import time
import traceback

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter

from ..core import get_model, resolve_device
from ..data.build import build_datasets, make_shapes, make_train_loader
from ..loss import YOLOXLoss
from ..utils.checkpoint import (
    PROJECT_ROOT,
    load_checkpoint,
    load_pretrained_weights,
    resolve_pretrained,
    save_checkpoint,
)
from ..utils.dashboard import start_dashboard
from ..utils.ema import ModelEMA
from ..utils.logger import Logger
from ..utils.recorder import TrainRecorder
from .evaluator import evaluate, evaluate_loss

__all__ = ["Trainer"]


def _grad_norm(model):
    """裁剪前的参数梯度总范数（L2）。关闭裁剪时用它监控梯度量级。"""
    sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            sq += float(p.grad.detach().pow(2).sum())
    return float(np.sqrt(sq))


def _rng_state():
    """续训用的随机状态（torch + numpy），随 last_ckpt 保存。"""
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}


CSV_HEAD = ["epoch", "mAP50", "mAP50_95", "lr", "loss", "val_loss", "grad_norm"]


def _migrate_metrics_csv(path):
    """把旧版 5 列 metrics.csv 补齐成 7 列，避免续训时写出错位的行。"""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    if not lines:
        return
    head = lines[0].split(",")
    if head[:5] != CSV_HEAD[:5] or len(head) >= len(CSV_HEAD):
        return
    out = [",".join(CSV_HEAD)]
    for ln in lines[1:]:
        out.append(ln + "," * max(0, len(CSV_HEAD) - len(ln.split(","))))
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


class Trainer:
    def __init__(self, cfg, exp_name=None, logger=None):
        self.cfg = cfg
        self.exp_name = str(exp_name or cfg.get("exp_name", "exp"))
        self.workdir = PROJECT_ROOT / "workdirs" / self.exp_name
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.logger = logger or Logger(self.workdir / "train.log")
        self.device = resolve_device(cfg.get("device", "auto"))
        self.metrics_path = self.workdir / "metrics.csv"
        self.model = None
        self.ema = None
        self.train_ds = None
        self.val_ds = None
        self.shapes = None
        self.iters_per_epoch = 0
        self.base_lr = 0.0
        self.recorder = None  # 实时看板数据源（metrics.jsonl），见 utils/recorder.py
        self.dashboard = None  # 自动拉起的实时看板子进程，见 utils/dashboard.py
        self.best_map_ = -1.0
        self.static_report = None  # 训练结束后生成的单文件看板路径

    # ------------------------------------------------------------------ 构造
    def _build(self):
        cfg = self.cfg
        tcfg = cfg["train"]

        self.train_ds, self.val_ds = build_datasets(cfg)
        nc = len(cfg["data"]["class_names"])

        self.model = get_model(cfg, num_classes=nc, device=str(self.device))
        n_param = sum(p.numel() for p in self.model.parameters())
        self.logger.info(
            f"模型 yolox_s | nc={nc} | 参数 {n_param/1e6:.2f}M | device={self.device} | "
            f"train {len(self.train_ds)} / val {len(self.val_ds)}"
        )

        # ---- 预训练权重（D6）：下载/离线失败时明确告警后从随机初始化继续
        spec = tcfg.get("pretrained", "none")
        pth = None
        try:
            pth = resolve_pretrained(spec)
        except RuntimeError as e:
            self.logger.warn(str(e))
            self.logger.warn("=> 退化为随机初始化继续训练（效果会明显变差，建议先解决权重问题）")
        if pth is not None:
            info = load_pretrained_weights(self.model, pth, num_classes=nc)
            self.logger.info(f"预训练 {pth} → 载入 {info['loaded']} 个 tensor，跳过 {len(info['skipped'])}")
            for k, why in info["skipped"][:6]:
                self.logger.info(f"  skip {k}: {why}")

        self.ema = (
            ModelEMA(self.model, decay=float(tcfg.get("ema_decay", 0.9998))) if tcfg.get("ema", True) else None
        )

        self.criterion = YOLOXLoss(cfg, num_classes=nc)

        self.base_lr = float(tcfg.get("basic_lr_per_img", 0.01 / 64)) * int(tcfg["batch_size"])
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.base_lr,
            momentum=float(tcfg.get("momentum", 0.9)),
            weight_decay=float(tcfg.get("weight_decay", 5e-4)),
            nesterov=True,
        )

        self.shapes = make_shapes(self.train_ds)
        self.iters_per_epoch = int(math.ceil(len(self.train_ds) / int(tcfg["batch_size"])))

    # ------------------------------------------------------------------ 调度
    def _lr_at(self, it, total_iters):
        tcfg = self.cfg["train"]
        warmup_iters = int(float(tcfg.get("warmup_epochs", 0)) * self.iters_per_epoch)
        min_lr = self.base_lr * float(tcfg.get("min_lr_ratio", 0.05))

        if warmup_iters > 0 and it < warmup_iters:
            return self.base_lr * float(it + 1) / warmup_iters
        if str(tcfg.get("lr_scheduler", "cosine")) == "const":
            return self.base_lr

        progress = (it - warmup_iters) / max(1, total_iters - warmup_iters)
        progress = min(1.0, max(0.0, progress))
        return min_lr + 0.5 * (self.base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    # ------------------------------------------------------------------ 训练
    def train(self, max_iters=None, resume=None):
        """训练入口：包一层状态机，保证看板能看到 running / finished / failed / killed。

        注意：`try` 里**不能直接 return** —— Python 的 `else` 只在 try 正常执行到末尾时触发，
        提前 return 会跳过 else（只走 finally），状态就永远停在 running。
        """
        summary = None
        try:
            summary = self._train_impl(max_iters, resume)
        except KeyboardInterrupt:
            self._record_state("killed", note="Ctrl+C 中断")
            self.logger.warn("收到 Ctrl+C，已中断；last_ckpt 可用于 --resume")
            raise
        except Exception:
            self._record_state("failed", error=traceback.format_exc(limit=8))
            raise
        else:
            self._record_state("finished", best_map=self.best_map_)
        finally:
            if self.recorder is not None:
                self.recorder.close()
            self._write_static_report()
        return summary

    def _reset_run_artifacts(self):
        """全新训练前把上一次同名实验的指标流挪走。

        `metrics.jsonl` 只追加写：同名实验重跑时旧记录还在，图表会把两次训练按文件顺序
        连成一条线（x 从 40 跳回 10，出现"下探又拉升"的假曲线）。这里把它备份成
        `metrics.prev.jsonl`（只留最近一份），events/ 直接清掉（TensorBoard 曲线同理）。

        `train.log` / `metrics.csv` 由各自写入方覆盖，不需要在这里处理。
        """
        moved = False
        metrics = self.workdir / "metrics.jsonl"
        if metrics.is_file() and metrics.stat().st_size > 0:
            prev = self.workdir / "metrics.prev.jsonl"
            prev.unlink(missing_ok=True)
            metrics.replace(prev)
            moved = True

        events = self.workdir / "events"
        if events.is_dir():
            shutil.rmtree(events, ignore_errors=True)

        if moved:
            self.logger.info("全新训练：上一次的指标已备份为 metrics.prev.jsonl，本轮从空曲线开始")

    def _write_static_report(self):
        """训练结束（含失败/中断）后生成单文件看板：workdirs/<exp>/训练看板.html。"""
        if self.recorder is None:
            return
        try:
            from ..utils.report import build_static_report

            self.static_report = build_static_report(self.workdir)
            self.logger.info(f"静态看板已生成: {self.static_report}")
        except Exception as e:  # noqa: BLE001 - 报告失败不该影响训练结果
            self.logger.warn(f"静态看板生成失败（不影响训练结果）: {type(e).__name__}: {e}")

    def _record_state(self, state, **extra):
        if self.recorder is not None:
            self.recorder.state(state, **extra)

    def _train_impl(self, max_iters=None, resume=None):
        cfg = self.cfg
        tcfg = cfg["train"]
        epochs = int(tcfg["epochs"])

        seed = int(cfg.get("seed", 0))
        np.random.seed(seed)
        torch.manual_seed(seed)

        if (self.workdir / "last_ckpt.pth").exists() and not resume:
            self.logger.warn(
                f"输出目录已存在上次实验: {self.workdir}\n"
                f"  本次会覆盖 last/best ckpt 与 metrics.csv；如需保留请改 exp_name 或加 --resume。"
            )

        self._build()

        start_epoch, best_map = 0, -1.0
        if resume:
            ckpt = load_checkpoint(resume, map_location=str(self.device))
            self.model.load_state_dict(ckpt["model"])
            if self.ema is not None and ckpt.get("ema"):
                self.ema.load_state_dict(ckpt["ema"])
                # 必须恢复预热计数：否则 d = decay*(1-exp(-0/2000)) = 0，
                # EMA 会被当前权重直接覆盖（等于把动量清零，best 会被未平滑权重刷掉）
                self.ema.num_updates = int(ckpt.get("ema_num_updates", 0))
                if self.ema.num_updates <= 0:
                    self.logger.warn(
                        "该 ckpt 没存 ema_num_updates（旧格式）→ EMA 预热计数从 0 开始，"
                        "前 ~2000 iter 的 EMA 会贴近在线权重；如需精确续训请重新保存 ckpt"
                    )
            if ckpt.get("optimizer"):
                self.optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = int(ckpt.get("start_epoch", 0))
            best_map = float(ckpt.get("best_map", -1.0))

            ckpt_epochs = ckpt.get("epochs")
            if ckpt_epochs is not None and int(ckpt_epochs) != epochs:
                self.logger.warn(
                    f"epochs 不一致：ckpt 训练时 epochs={ckpt_epochs}，本次 epochs={epochs}。\n"
                    f"  cosine 计划会按 {epochs} 重排，学习率可能从 {self.base_lr:.2e} 附近突跳（等价二次 warmup）。\n"
                    f"  建议保持相同 epochs；确实要改就当作新实验（换 exp_name）并从头训。"
                )

            rng = ckpt.get("rng")
            if isinstance(rng, dict):
                try:
                    torch.set_rng_state(rng["torch"])
                    np.random.set_state(rng["numpy"])
                except (KeyError, TypeError, RuntimeError) as e:  # noqa: BLE001 - 旧 ckpt 没有 rng 字段
                    self.logger.warn(f"续训恢复 RNG 状态失败（继续训练，仅影响可复现性）: {e}")

            ema_info = f"，EMA 更新次数 {self.ema.num_updates}" if self.ema is not None else ""
            self.logger.info(
                f"续训: {resume} → 从 epoch {start_epoch + 1}/{epochs} 继续，best mAP={best_map:.4f}{ema_info}"
            )

        total_iters = epochs * self.iters_per_epoch
        global_it = start_epoch * self.iters_per_epoch
        max_iters = int(max_iters) if max_iters else None

        # 全新训练：清掉上一次同名实验的指标流，避免看板/报告把两次训练画在一条线上
        # （续训不动：续训本来就要接着上一段继续画）
        if not resume:
            self._reset_run_artifacts()

        writer = SummaryWriter(str(self.workdir / "events"))
        self.logger.info(
            f"开始训练: epochs={epochs} iters/epoch={self.iters_per_epoch} batch={tcfg['batch_size']} "
            f"lr={self.base_lr:.6g} size_mode={cfg['data']['size_mode']}"
        )

        # 实时看板数据源（只追加写，看板进程只读；见 scripts/serve_dashboard.py）
        self.recorder = TrainRecorder(
            self.workdir,
            exp_name=self.exp_name,
            meta={
                "device": str(self.device),
                "num_classes": len(cfg["data"]["class_names"]),
                "epochs": epochs,
                "iters_per_epoch": self.iters_per_epoch,
                "total_iters": total_iters,
                "max_iters": max_iters,
                "batch_size": int(tcfg["batch_size"]),
                "size_mode": cfg["data"]["size_mode"],
                "warmup_epochs": float(tcfg.get("warmup_epochs", 0)),
                "print_interval": int(tcfg.get("print_interval", 10)),
                "no_aug_epochs": int(tcfg.get("no_aug_epochs", 0)),
                "resume_from": str(resume) if resume else None,
                "torch": torch.__version__,
            },
        )
        self.recorder.state("running", start_epoch=start_epoch, best_map=best_map)

        # 训练一开始就把实时看板拉起来（独立子进程；端口被占自动顺延，失败只告警）
        self.dashboard = start_dashboard(
            exp=self.exp_name,
            logger=self.logger,
            enabled=bool(tcfg.get("dashboard", True)),
            port=int(tcfg.get("dashboard_port", 8080)),
        )

        if self.metrics_path.exists() and not resume:
            self.metrics_path.unlink()
        if self.metrics_path.exists():
            _migrate_metrics_csv(self.metrics_path)  # 续训进旧实验：补齐列，避免错位
        if not self.metrics_path.exists():
            with self.metrics_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_HEAD)

        last_report = None
        t_start = time.time()
        stop = False
        last_epoch = start_epoch
        lr = self.base_lr

        for epoch in range(start_epoch, epochs):
            # ---- 末尾 no_aug：关闭 mosaic / mixup（官方策略）
            no_aug = int(tcfg.get("no_aug_epochs", 0))
            closing = epoch >= epochs - no_aug
            self.train_ds.enable_mosaic = not closing
            self.train_ds.enable_mixup = not closing

            loader, _sampler = make_train_loader(cfg, self.train_ds, self.shapes, epoch)
            self.model.train()

            loss_sum, loss_n = 0.0, 0
            gn_sum, gn_n = 0.0, 0
            clip_v = float(tcfg.get("clip_grad", 0) or 0)
            epoch_t0 = time.time()

            for images, targets, _metas in loader:
                lr = self._lr_at(global_it, total_iters)
                for g in self.optimizer.param_groups:
                    g["lr"] = lr

                images = images.to(self.device, non_blocking=False)
                targets = targets.to(self.device, non_blocking=False)

                pred = self.model(images)
                losses = self.criterion(pred, targets)

                self.optimizer.zero_grad()
                losses["total"].backward()
                # clip_grad_norm_ 的返回值就是**裁剪前**的总范数，正好用来监控裁剪是否过紧
                if clip_v > 0:
                    grad_norm = float(clip_grad_norm_(self.model.parameters(), clip_v))
                else:
                    grad_norm = _grad_norm(self.model)
                self.optimizer.step()

                if self.ema is not None:
                    self.ema.update(self.model)

                global_it += 1
                loss_sum += float(losses["total"].detach())
                loss_n += 1
                gn_sum += grad_norm
                gn_n += 1

                if global_it % int(tcfg.get("print_interval", 10)) == 0:
                    self.logger.info(
                        f"epoch {epoch + 1}/{epochs} it {global_it}/{total_iters} lr {lr:.3e} "
                        f"loss {float(losses['total'].detach()):.4f} (iou {float(losses['iou']):.3f} "
                        f"obj {float(losses['obj']):.3f} cls {float(losses['cls']):.3f}) "
                        f"num_fg {losses['num_fg']:.0f} gn {grad_norm:.1f}"
                    )
                    writer.add_scalar("train/loss", float(losses["total"].detach()), global_it)
                    writer.add_scalar("train/iou", float(losses["iou"]), global_it)
                    writer.add_scalar("train/obj", float(losses["obj"]), global_it)
                    writer.add_scalar("train/cls", float(losses["cls"]), global_it)
                    writer.add_scalar("train/lr", lr, global_it)
                    writer.add_scalar("train/grad_norm", grad_norm, global_it)
                    writer.flush()  # 让 events 可被看板/TB 即时读到

                    self.recorder.iter(
                        epoch=epoch + 1,
                        total_epochs=epochs,
                        it_in_epoch=global_it - epoch * self.iters_per_epoch,
                        iters_per_epoch=self.iters_per_epoch,
                        global_iter=global_it,
                        total_iters=total_iters,
                        lr=lr,
                        losses={
                            "total": float(losses["total"].detach()),
                            "iou": float(losses["iou"]),
                            "obj": float(losses["obj"]),
                            "cls": float(losses["cls"]),
                        },
                        num_fg=losses["num_fg"],
                        grad_norm=grad_norm,
                    )

                if max_iters is not None and global_it >= max_iters:
                    self.logger.info(f"达到 --max-iters={max_iters}，提前结束（冒烟模式）")
                    stop = True
                    break

            avg_loss = loss_sum / max(1, loss_n)
            gn_avg = (gn_sum / gn_n) if gn_n else None
            last_epoch = epoch + 1
            self.recorder.epoch(epoch + 1, epochs, avg_loss, time.time() - epoch_t0, lr, grad_norm_avg=gn_avg)
            save_checkpoint(
                self.workdir / "last_ckpt.pth",
                self.model,
                self.ema,
                self.optimizer,
                epoch=epoch + 1,
                best_map=best_map,
                cfg=cfg,
                epochs=epochs,
                extra={"rng": _rng_state()},
            )

            if stop:
                self.logger.info(f"last ckpt 已保存: {self.workdir / 'last_ckpt.pth'}（epoch {epoch + 1}，loss {avg_loss:.4f}）")
                break

            # ---- 评估（EMA 权重）+ 记录
            eval_itv = int(tcfg.get("eval_interval", 5))
            is_last = epoch == epochs - 1
            eval_model = self.ema.ema if self.ema is not None else self.model
            if (epoch + 1) % eval_itv == 0 or is_last:
                report = evaluate(cfg, eval_model, self.val_ds, logger=self.logger)
                last_report = report
                m50, m5095 = report["mAP50"], report["mAP50_95"]

                # ---- val loss：判断欠拟合/饱和/过拟合的唯一量化依据（失败不影响 mAP）
                val_loss = None
                if bool(tcfg.get("log_val_loss", True)):
                    try:
                        val_loss = evaluate_loss(cfg, eval_model, self.criterion, self.val_ds, logger=self.logger)["total"]
                        writer.add_scalar("val/loss", val_loss, epoch + 1)
                        if m50 is not None:
                            self.logger.info(
                                f"loss 对照 train {avg_loss:.3f} / val {val_loss:.3f} "
                                f"(train 含增强，绝对值不可直接比；只看 val 是否随 epoch 回升)"
                            )
                    except Exception as e:  # noqa: BLE001 - 统计项失败不该打断训练
                        self.logger.warn(f"val loss 计算失败（不影响 mAP）: {type(e).__name__}: {e}")

                with self.metrics_path.open("a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(
                        [
                            epoch + 1,
                            "" if m50 is None else f"{m50:.6f}",
                            "" if m5095 is None else f"{m5095:.6f}",
                            f"{lr:.6e}",
                            f"{avg_loss:.6f}",
                            "" if val_loss is None else f"{val_loss:.6f}",
                            "" if gn_avg is None else f"{gn_avg:.4f}",
                        ]
                    )
                if m5095 is not None:
                    writer.add_scalar("val/mAP50", m50 or 0.0, epoch + 1)
                    writer.add_scalar("val/mAP50_95", m5095, epoch + 1)
                    if m5095 > best_map:
                        best_map = m5095
                        save_checkpoint(
                            self.workdir / "best_ckpt.pth",
                            self.model,
                            self.ema,
                            self.optimizer,
                            epoch=epoch + 1,
                            best_map=best_map,
                            cfg=cfg,
                            epochs=epochs,
                        )
                        self.logger.info(f"best ckpt 更新: mAP50-95={best_map:.4f} (epoch {epoch + 1})")
                self.recorder.eval(
                    epoch + 1,
                    report,
                    best_map=best_map if m5095 is not None else None,
                    is_best=bool(m5095 is not None and m5095 >= best_map),
                    val_loss=val_loss,
                )
                self.best_map_ = best_map

            self.logger.info(
                f"epoch {epoch + 1}/{epochs} 完成 | avg loss {avg_loss:.4f} | 用时 {time.time() - epoch_t0:.1f}s "
                f"| 累计 {(time.time() - t_start)/60:.1f} min"
            )

        writer.close()
        self.best_map_ = best_map

        summary = {
            "exp_name": self.exp_name,
            "workdir": str(self.workdir),
            "best_map50_95": best_map,
            "last_epoch": last_epoch,
            "report": last_report,
        }
        self.logger.info(f"训练结束，输出目录: {self.workdir}")
        return summary
