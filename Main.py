from __future__ import annotations

import argparse
import json

from fedrec_pipeline.experiment import ExperimentConfig, run_experiment, run_multiple_experiments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="联邦推荐基线与 CoLR 对比实验入口")
    parser.add_argument("--mode", choices=["single", "compare"], default="compare")
    parser.add_argument("--method", choices=["baseline", "colr", "colr_genre"], default="baseline")
    parser.add_argument("--data-root", default="data/ml-100k")
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--clients-per-round", type=int, default=50)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--num-eval-negatives", type=int, default=99)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", default="outputs")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = ExperimentConfig(
        data_root=args.data_root,
        embedding_dim=args.embedding_dim,
        rank=args.rank,
        rounds=args.rounds,
        clients_per_round=args.clients_per_round,
        local_epochs=args.local_epochs,
        lr=args.lr,
        top_k=args.top_k,
        num_eval_negatives=args.num_eval_negatives,
        seed=args.seed,
        output_dir=args.output_dir,
    )

    if args.mode == "compare":
        results = run_multiple_experiments(config)
        compact = {
            name: {
                "final_hr": round(result["final_hr"], 4),
                "final_ndcg": round(result["final_ndcg"], 4),
                "total_communication_mb": round(result["total_communication_mb"], 4),
            }
            for name, result in results.items()
        }
        print(json.dumps(compact, indent=2, ensure_ascii=False))
        return

    result = run_experiment(config, method=args.method)
    compact = {
        "method": result["method"],
        "final_hr": round(result["final_hr"], 4),
        "final_ndcg": round(result["final_ndcg"], 4),
        "total_communication_mb": round(result["total_communication_mb"], 4),
        "sample_recommendations_user_0": result["sample_recommendations_user_0"],
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
