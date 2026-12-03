#!/usr/bin/env python3
"""Evaluate a MiniZero Galcon model (.pt) against galcon-bot-arena benchmark bots.

Zero LightZero dependency — uses ONLY MiniZero (build/galcon/minizero_galcon + minizero_py)
and galcon-bot-arena (galcon_bot_arena.bots + galcon_bot_arena.sim).

Usage:
    PYTHONPATH=. python3 tools/eval_galcon_bots.py \
        --model path/to/weight_iter_N.pt \
        --cfg cfg/galcon_gaz.cfg \
        --opponents random,expand,sparky,waffleopt \
        --num-seeds 8 \
        --simulations 50
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from build.galcon import minizero_py as mz_py
from galcon_bot_arena.bots import list_bots, make_bot
from galcon_bot_arena.sim.sim import Fleet as ArenaFleet
from galcon_bot_arena.sim.sim import GalconSim, Planet as ArenaPlanet, SendOrder


def resolve_arena_bots(spec: Optional[str | Sequence[str]] = "all") -> List[str]:
    """Delegate default benchmark bot lists to galcon-bot-arena's registry (list_bots())."""
    if spec is None:
        return list(list_bots())
    if isinstance(spec, str):
        raw = spec.strip()
        if not raw or raw.lower() == "all":
            return list(list_bots())
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    else:
        tokens = [str(tok).strip() for tok in spec if str(tok).strip()]
    if not tokens or (len(tokens) == 1 and tokens[0].lower() == "all"):
        return list(list_bots())
    return tokens


def _cell_of(x: float, y: float, grid_w: int = 8, grid_h: int = 8, max_x: float = 100.0, max_y: float = 100.0, sq: float = 25.0) -> int:
    gx = max(0, min(grid_w - 1, int(math.floor((x + max_x) / sq))))
    gy = max(0, min(grid_h - 1, int(math.floor((y + max_y) / sq))))
    return gy * grid_w + gx


def _build_arena_sim(env: mz_py.Environment, max_x: float = 100.0, max_y: float = 100.0) -> GalconSim:
    planets = [
        ArenaPlanet(
            id=int(p["id"]),
            owner=int(p["owner"]),
            ships=float(p["ships"]),
            x=float(p["x"]) + max_x,
            y=float(p["y"]) + max_y,
            production=float(p["production"]),
            radius=float(p["radius"]),
        )
        for p in env.get_planets()
    ]
    fleets = [
        ArenaFleet(
            id=int(f["id"]),
            owner=int(f["owner"]),
            ships=float(f["ships"]),
            x=float(f["x"]) + max_x,
            y=float(f["y"]) + max_y,
            source=int(f["source"]),
            target=int(f["target_id"]),
            radius=float(f["radius"]),
            num_units=int(f["num_units"]),
        )
        for f in env.get_fleets()
    ]
    return GalconSim(
        planets,
        fleets,
        width=2.0 * max_x,
        height=2.0 * max_y,
        fleet_speed=40.0,
        tick_dt=0.25,
        max_ticks=100,
        tick=env.step_count() // 2,
        allow_redirect=False,
        physics_substeps=5,
        use_cpp=False,
    )


def _bot_pick_action(bot, bot_name: str, env: mz_py.Environment, player: int, rng: np.random.RandomState) -> int:
    legal = env.legal_actions()
    if len(legal) <= 1:
        return 0
    if bot_name == "pass":
        return 0
    if bot_name == "random":
        non_pass = [a for a in legal if a > 0]
        return int(non_pass[rng.randint(len(non_pass))]) if non_pass else 0

    max_x = 100.0
    max_y = 100.0
    sim = _build_arena_sim(env, max_x=max_x, max_y=max_y)
    orders = bot.act(sim, player)
    if not orders:
        return 0

    legal_set = set(legal)
    for order in orders:
        if isinstance(order, SendOrder):
            src_p = sim.planets.get(order.src_id)
            dst_p = sim.planets.get(order.dst_id)
            if src_p is None or dst_p is None:
                continue
            src_cell = _cell_of(src_p.x - max_x, src_p.y - max_y, max_x=max_x, max_y=max_y)
            dst_cell = _cell_of(dst_p.x - max_x, dst_p.y - max_y, max_x=max_x, max_y=max_y)
            act_id = 1 + src_cell * 64 + dst_cell
            if act_id in legal_set:
                return act_id
    return 0


class MiniZeroConsolePlayer:
    """Persistent C++ LibTorch MiniZero console worker."""

    def __init__(self, model_pt: Path, cfg_path: Path, simulations: int, gpu_id: int = 0) -> None:
        exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = "" if gpu_id < 0 else str(gpu_id)
        if gpu_id < 0:
            env_vars.setdefault("OMP_NUM_THREADS", "1")
            env_vars.setdefault("MKL_NUM_THREADS", "1")
        conf_str = (
            f"nn_file_name={model_pt}:"
            f"actor_num_simulation={simulations}:"
            f"actor_use_gumbel_noise=false:"
            f"actor_use_dirichlet_noise=false:"
            f"actor_select_action_by_count=true:actor_select_action_by_softmax_count=false:"
            f"actor_resign_threshold=-1.0:program_quiet=true"
        )
        self.proc = subprocess.Popen(
            [str(exe), "-mode", "console", "-conf_file", str(cfg_path), "-conf_str", conf_str],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env_vars,
            bufsize=1,
        )

    def _cmd(self, line: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        out_lines = []
        while True:
            resp = self.proc.stdout.readline()
            if not resp:
                raise RuntimeError(f"MiniZero console exited unexpectedly after: {line}")
            resp = resp.rstrip("\r\n")
            if resp == "":
                if out_lines:
                    break
                continue
            out_lines.append(resp)
            if resp.startswith("?") or (resp.startswith("=") and len(out_lines) >= 1):
                # Consume trailing blank line of GTP response
                _ = self.proc.stdout.readline()
                break
        joined = "\n".join(out_lines)
        if joined.startswith("?"):
            raise RuntimeError(f"MiniZero console error on '{line}': {joined}")
        return joined.lstrip("= ").strip()

    def load_model(self, model_pt: Path) -> None:
        self._cmd(f"load_model {model_pt}")

    def reset_seed(self, seed: int) -> None:
        self._cmd(f"set_seed {seed}")

    def play(self, player: int, action_id: int) -> None:
        color = "B" if player == 1 else "W"
        self._cmd(f"play {color} {action_id}")

    def genmove(self, player: int) -> int:
        color = "B" if player == 1 else "W"
        tok = self._cmd(f"genmove {color}")
        if tok.upper() == "PASS" or tok == "0":
            return 0
        if tok[0] in ("S", "R") and "->" in tok:
            is_redir = tok[0] == "R"
            src_s, dst_s = tok[1:].split("->")
            sx, sy = (int(v) for v in src_s.split(","))
            dx, dy = (int(v) for v in dst_s.split(","))
            src_cell = sy * 8 + sx
            dst_cell = dy * 8 + dx
            return (4097 if is_redir else 1) + src_cell * 64 + dst_cell
        return int(tok)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
                self.proc.wait()


class MiniZeroPolicyPlayer:
    """Fast raw TorchScript policy argmax player (0 MCTS simulations)."""

    def __init__(self, model_pt: Path, gpu_id: int = 0) -> None:
        self.device = torch.device(f"cuda:{gpu_id}" if (gpu_id >= 0 and torch.cuda.is_available()) else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(1)
        self.net = torch.jit.load(str(model_pt), map_location=self.device)
        self.net.eval()

    def pick_action(self, env: mz_py.Environment) -> int:
        legal = env.legal_actions()
        if len(legal) <= 1:
            return legal[0] if legal else 0
        feat = torch.from_numpy(np.array(env.features(0), dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.net(feat)["policy_logit"][0].cpu().numpy()
        best_a = max(legal, key=lambda a: float(logits[a]))
        return int(best_a)


def evaluate(
    model_pt: Path,
    cfg_path: Path,
    opponents: List[str],
    num_seeds: int,
    simulations: int,
    gpu_id: int,
    base_seed: int,
) -> Dict[str, Dict[str, float]]:
    assert mz_py.load_config_file(str(cfg_path))
    env = mz_py.Environment()

    console_player: Optional[MiniZeroConsolePlayer] = None
    policy_player: Optional[MiniZeroPolicyPlayer] = None
    if simulations > 0:
        console_player = MiniZeroConsolePlayer(model_pt, cfg_path, simulations=simulations, gpu_id=gpu_id)
    else:
        policy_player = MiniZeroPolicyPlayer(model_pt, gpu_id=gpu_id)

    results: Dict[str, Dict[str, float]] = {}
    try:
        for opp_name in opponents:
            wins = draws = losses = 0
            total_steps = 0
            for s_idx in range(num_seeds):
                map_seed = base_seed + s_idx
                for mz_player in (1, 2):
                    bot = make_bot(opp_name) if opp_name not in ("random", "pass") else None
                    if bot is not None and hasattr(bot, "reset"):
                        bot.reset()
                    rng = np.random.RandomState(map_seed * 17 + mz_player)

                    env.reset_seed(map_seed)
                    if console_player is not None:
                        console_player.reset_seed(map_seed)

                    while not env.is_terminal():
                        cur = env.turn()
                        if cur == mz_player:
                            if console_player is not None:
                                act_id = console_player.genmove(cur)
                            else:
                                assert policy_player is not None
                                act_id = policy_player.pick_action(env)
                        else:
                            act_id = _bot_pick_action(bot, opp_name, env, cur, rng)
                            if console_player is not None:
                                console_player.play(cur, act_id)
                        assert env.act(act_id), f"Illegal action {act_id} by player {cur}"

                    score_p1 = float(env.eval_score(False))
                    mz_score = score_p1 if mz_player == 1 else -score_p1
                    if mz_score > 0.0:
                        wins += 1
                    elif mz_score < 0.0:
                        losses += 1
                    else:
                        draws += 1
                    total_steps += env.step_count()

            n_games = wins + draws + losses
            mean_ret = (wins - losses) / max(1, n_games)
            win_rate = (wins + 0.5 * draws) / max(1, n_games)
            results[opp_name] = {
                "games": n_games,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "win_rate": win_rate,
                "mean_return": mean_ret,
                "avg_steps": total_steps / max(1, n_games),
            }
            print(
                f"[vs {opp_name:10s}] {wins}W/{draws}D/{losses}L  "
                f"win_rate={win_rate * 100:5.1f}%  mean_return={mean_ret:+.3f}  "
                f"avg_steps={total_steps / max(1, n_games):.1f}",
                flush=True,
            )
    finally:
        if console_player is not None:
            console_player.close()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MiniZero Galcon checkpoint against galcon-bot-arena bots")
    parser.add_argument("--model", required=True, type=Path, help="Path to TorchScript .pt checkpoint")
    parser.add_argument("--cfg", default=MINIZERO_ROOT / "cfg" / "galcon_gaz.cfg", type=Path)
    parser.add_argument("--opponents", default="all", type=str, help="Comma-separated bot names or 'all' (default: all from galcon-bot-arena)")
    parser.add_argument("--num-seeds", default=8, type=int, help="Paired side-swapped seeds (2*num_seeds games/bot)")
    parser.add_argument("--simulations", default=50, type=int, help="MCTS simulations (0 = raw policy argmax)")
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--base-seed", default=100000, type=int)
    args = parser.parse_args()

    opps = resolve_arena_bots(args.opponents)
    evaluate(
        model_pt=args.model,
        cfg_path=args.cfg,
        opponents=opps,
        num_seeds=args.num_seeds,
        simulations=args.simulations,
        gpu_id=args.gpu,
        base_seed=args.base_seed,
    )


if __name__ == "__main__":
    main()
