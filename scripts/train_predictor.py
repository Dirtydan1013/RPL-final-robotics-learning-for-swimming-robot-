"""Stage I: fit the self-pressure module in vortex-free water, train a force
predictor on the training flows, and score it on every level of unseen flow.

    python scripts/train_predictor.py --kind structured --seed 0
    python scripts/train_predictor.py --baselines            # persistence and no-vortex physics only

Writes ``runs/predictor/<kind>_s<seed>/`` with ``model.pt`` and ``metrics.json``
(error against prediction horizon for train, L1, L2, L3-gas, L3-dipoles).
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fsi_sim import models as M                                  # noqa: E402

LEVELS = ["L1", "L2", "L3-gas", "L3-dipoles"]


def batches(d, size, generator):
    E = d["obs"].shape[0]
    perm = torch.randperm(E, generator=generator, device="cpu").to(d["obs"].device)
    for i in range(0, E, size):
        idx = perm[i:i + size]
        yield {k: (v[idx] if torch.is_tensor(v) and v.shape[0] == E else v) for k, v in d.items()}


def fit_self_model(calib, epochs, seed, log):
    """Regress the sensor readings in vortex-free water, where they are purely self-induced."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = M.SelfPressure().to(calib["obs"].device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        tot = n = 0
        for b in batches(calib, 128, gen):
            p, acc, prev = M.onboard(b)
            loss = (model(acc, prev)[0] - p).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, n = tot + loss.item(), n + 1
        sched.step()
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"  self-pressure epoch {ep:3d}  mse {tot / n:.4f}  coef {model.coef.tolist()}")
    return model


@torch.no_grad()
def self_model_quality(model, d):
    """Share of the true self-induced pressure variance that the module explains."""
    p, acc, prev = M.onboard(d)
    p_hat, _ = model(acc, prev, p)
    resid = (p_hat - d["p_self"])[:, 10:]
    return 1.0 - float(resid.pow(2).mean() / d["p_self"][:, 10:].var())


@torch.no_grad()
def score(predict, d, horizon, chunk=256):
    """Horizon errors of ``predict(batch) -> (pred, target)`` over a whole dataset:
    ``station`` for windows that start near the target (the headline number) and
    ``all`` for every window."""
    preds, targets = [], []
    E = d["obs"].shape[0]
    for i in range(0, E, chunk):
        b = {k: (v[i:i + chunk] if torch.is_tensor(v) and v.shape[0] == E else v)
             for k, v in d.items()}
        p, t = predict(b)
        preds.append(p)
        targets.append(t)
    pred, target = torch.cat(preds), torch.cat(targets)
    return {"station": M.horizon_errors(pred, target, d, mask=M.on_station(d, horizon)),
            "all": M.horizon_errors(pred, target, d)}


@torch.no_grad()
def uncertainty(model, d, horizon, chunk=256):
    """Does the model know when it is wrong?  RMS error it predicts for itself against the
    RMS error it actually makes (both relative to the typical force), per look-ahead step,
    over the windows that start near the target."""
    var, err2, tgt2 = [], [], []
    E = d["obs"].shape[0]
    for i in range(0, E, chunk):
        b = {k: (v[i:i + chunk] if torch.is_tensor(v) and v.shape[0] == E else v)
             for k, v in d.items()}
        pred, target = model(b, horizon)
        m = M.on_station(b, horizon)
        var.append((torch.exp(model.last_logvar) * model.f_scale ** 2)[m])
        err2.append((pred - target).pow(2).sum(-1)[m])
        tgt2.append(target.pow(2).sum(-1)[m])
    scale = torch.cat(tgt2).mean().sqrt()
    return {"predicted": (torch.cat(var).mean(0).sqrt() / scale).tolist(),
            "actual": (torch.cat(err2).mean(0).sqrt() / scale).tolist()}


def brief(results, key="station"):
    return "  ".join(f"{k} {v[key]['force'][0]:.2f}/{v[key]['force'][-1]:.2f}" for k, v in results.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="structured", choices=M.KINDS)
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--self-epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--calm-weight", type=float, default=1.0,
                    help="weight of the vortex-free constraint for --kind joint")
    ap.add_argument("--train-episodes", type=int, default=None,
                    help="use only the first n episodes of each training set")
    ap.add_argument("--train-sets", nargs="+", default=["train"],
                    help="dataset names to train on; several are joined")
    ap.add_argument("--sensing", default="p8",
                    help="surface sensors the model reads, e.g. p8, dp8, p32, p8+q8 (see "
                         "fsi_sim.models.sensors); anything but p8 needs --data written with --sensing")
    ap.add_argument("--rnn", default="gru", choices=["gru", "lstm"],
                    help="encoder cell; lstm to start a recurrent policy from it (train_policy.py --init)")
    ap.add_argument("--tag", default=None, help="name of the run instead of the model kind")
    ap.add_argument("--data", default="data")
    ap.add_argument("--levels", nargs="+", default=LEVELS,
                    help="held-out sets to score on; the first one is also scored during training")
    ap.add_argument("--out", default="runs/predictor")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    name = "baselines" if args.baselines else f"{args.tag or args.kind}_s{args.seed}"
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    dev = args.device
    gpu = ""
    if dev.startswith("cuda"):
        gpu = torch.cuda.get_device_name()
        if torch.cuda.get_device_capability() < (7, 5):
            # the bundled cuDNN refuses older GPUs (e.g. V100); PyTorch's own kernels still work
            torch.backends.cudnn.enabled = False
            gpu += ", cuDNN off"
    log(f"{name}: device {dev} {gpu}, torch {torch.__version__}")
    data = {k: M.load(os.path.join(args.data, k + ".npz"), dev) for k in args.levels}
    first = args.levels[0]
    H = args.horizon

    if args.baselines:
        results = {}
        fns = [("persistence", M.persistence), ("no_vortex_physics", M.no_vortex_physics)]
        if first.startswith("ns-"):
            fns = fns[:1]                      # the drag law of the point-vortex model does not apply
        for label, fn in fns:
            results[label] = {k: score(lambda b: (fn(b, H), M.windows(b, H)[1]), d, H)
                              for k, d in data.items()}
            log(f"{label:>18}: " + brief(results[label]))
        json.dump(dict(args=vars(args), results=results), open(os.path.join(out, "metrics.json"), "w"),
                  indent=1)
        return

    parts = []
    for set_name in args.train_sets:
        part = M.load(os.path.join(args.data, set_name + ".npz"), dev)
        E = part["obs"].shape[0]
        n = args.train_episodes or E
        parts.append({k: (v[:n] if torch.is_tensor(v) and v.shape[0] == E else v)
                      for k, v in part.items()})
    train = {k: (torch.cat([p[k] for p in parts]) if torch.is_tensor(v) and v.dim() > 0
                 and v.shape[0] == parts[0]["obs"].shape[0] else v)
             for k, v in parts[0].items()}
    del parts
    extra = {}
    self_model = None
    if args.kind == "structured":
        calib = M.load(os.path.join(args.data, "calib.npz"), dev)
        self_model = fit_self_model(calib, args.self_epochs, args.seed, log)
        extra["self_pressure_explained"] = {k: self_model_quality(self_model, d)
                                            for k, d in {"calib": calib, "train": train, **data}.items()}
        extra["self_pressure_coef"] = self_model.coef.tolist()
        log("  share of true self-pressure explained: " + "  ".join(
            f"{k} {v:.3f}" for k, v in extra["self_pressure_explained"].items()))

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    calib = M.load(os.path.join(args.data, "calib.npz"), dev) if args.kind == "joint" else None
    model = M.ForcePredictor(args.kind, args.hidden, self_model, sensing=args.sensing, rnn=args.rnn).to(dev)
    with torch.no_grad():
        model.fit_scales(train)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    log(f"  {sum(p.numel() for p in params):,} trainable parameters, "
        f"{train['obs'].shape[0]} training episodes")
    t0 = time.time()
    history = []
    for ep in range(args.epochs):
        model.train()
        tot = n = 0
        for b in batches(train, args.batch, gen):
            pred, target = model(b, H)
            ok = M.in_bounds(b, H)                      # windows in which the body stayed in bounds
            loss = ((pred - target) / model.f_scale).pow(2)[ok].mean()
            if args.kind == "residual":
                # uncertainty of the prediction, fitted on the errors without changing the prediction
                e2 = ((pred.detach() - target) / model.f_scale).pow(2).sum(-1)
                loss = loss + 0.5 * (e2 * torch.exp(-model.last_logvar) + model.last_logvar).mean()
            if args.kind == "joint":
                # in vortex-free water the whole reading is self-induced: the flow part must vanish
                c = next(batches(calib, args.batch, gen))
                p, acc, prev = M.onboard(c)
                loss = loss + args.calm_weight * ((model.self_model(acc, prev, p)[0] - p) / 3.0).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot, n = tot + loss.item(), n + 1
        sched.step()
        if ep % 5 == 0 or ep == args.epochs - 1:
            model.eval()
            val = score(lambda b: model(b, H), data[first], H)
            history.append(dict(epoch=ep, train_loss=tot / n, L1_force=val["station"]["force"]))
            log(f"  epoch {ep:3d}  train loss {tot / n:.4f}  {first} on-station force error "
                f"h=1 {val['station']['force'][0]:.3f} h={H} {val['station']['force'][-1]:.3f}  "
                f"({time.time() - t0:.0f} s)")

    model.eval()
    results = {k: score(lambda b: model(b, H), d, H) for k, d in {"train": train, **data}.items()}
    log("  final on-station force error (h=1 / h=%d): " % H + brief(results))
    log("  final force error, all windows (h=1 / h=%d): " % H + brief(results, "all"))
    if args.kind == "joint":
        extra["self_pressure_explained"] = {
            k: self_model_quality(model.self_model, d)
            for k, d in {"calib": calib, "train": train, **data}.items()}
        log("  share of true self-pressure explained: " + "  ".join(
            f"{k} {v:.3f}" for k, v in extra["self_pressure_explained"].items()))
    if args.kind == "residual":
        extra["drag_coefficient"] = float(0.5 * torch.exp(model.log_drag.detach()))
        extra["uncertainty"] = {k: uncertainty(model, d, H) for k, d in data.items()}
        log(f"  learned drag coefficient {extra['drag_coefficient']:.3f} (simulator: 0.5)")
        log("  predicted / actual error at h=4, on station: " + "  ".join(
            f"{k} {v['predicted'][3]:.2f}/{v['actual'][3]:.2f}" for k, v in extra["uncertainty"].items()))
    torch.save(dict(state=model.state_dict(), kind=args.kind, hidden=args.hidden, sensing=args.sensing,
                    rnn=args.rnn),
               os.path.join(out, "model.pt"))
    json.dump(dict(args=vars(args), results=results, history=history, seconds=time.time() - t0, **extra),
              open(os.path.join(out, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
