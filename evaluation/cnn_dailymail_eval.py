#!/usr/bin/env python3
"""
RAGAS evaluation using the CNN / DailyMail summarization dataset.

Loads samples from the 'abisee/cnn_dailymail' dataset, transforms them into
RAGAS-compatible format, then computes evaluation metrics and generates reports.

Uses local sentence-transformers embeddings when OpenAI API is unavailable.

Usage:
    python evaluation/cnn_dailymail_eval.py                          # 10 samples, test split (local)
    python evaluation/cnn_dailymail_eval.py --samples 50             # 50 samples
    python evaluation/cnn_dailymail_eval.py --split validation       # use validation split
    python evaluation/cnn_dailymail_eval.py --api                    # use OpenAI API (needs key)
    python evaluation/cnn_dailymail_eval.py --format html --verbose
"""

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent
sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Local embedding-based RAGAS metric computation
# ---------------------------------------------------------------------------

class LocalRagasEvaluator:
    """Compute RAGAS-like metrics using local sentence-transformers embeddings.

    This provides approximate scores without requiring OpenAI API keys.
    Metrics computed:
      - faithfulness: average cosine similarity between answer sentences and context
      - answer_relevancy: cosine similarity between question and answer embeddings
      - context_precision: how precisely each context sentence matches ground truth
      - context_recall: coverage of ground truth by context sentences
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def _split_sentences(self, text: str) -> List[str]:
        """Simple sentence splitting."""
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    def compute_metrics(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: str,
    ) -> Dict[str, float]:
        """Compute all 4 RAGAS metrics locally."""
        results = {}

        # --- Faithfulness: how well answer is supported by context ---
        try:
            answer_sentences = self._split_sentences(answer) if len(answer) > 50 else [answer]
            context_text = " ".join(contexts) if contexts else ""

            if answer_sentences and context_text:
                ans_emb = self.model.encode(answer_sentences)
                ctx_emb = self.model.encode([context_text])

                faithfulness_scores = []
                for a_emb in ans_emb:
                    sim = self._cosine_sim(a_emb, ctx_emb[0])
                    faithfulness_scores.append(sim)
                results["faithfulness"] = round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
            else:
                results["faithfulness"] = 0.0
        except Exception:
            results["faithfulness"] = 0.0

        # --- Answer Relevancy: similarity between question and answer ---
        try:
            if question and answer:
                q_emb = self.model.encode([question])
                a_emb = self.model.encode([answer])
                results["answer_relevancy"] = round(self._cosine_sim(q_emb[0], a_emb[0]), 4)
            else:
                results["answer_relevancy"] = 0.0
        except Exception:
            results["answer_relevancy"] = 0.0

        # --- Context Precision: similarity between context and ground truth ---
        try:
            if contexts and ground_truth:
                ctx_embs = self.model.encode(contexts)
                gt_emb = self.model.encode([ground_truth])

                precision_scores = []
                for c_emb in ctx_embs:
                    sim = self._cosine_sim(c_emb, gt_emb[0])
                    precision_scores.append(sim)

                # Context precision: average of best matching context sentences
                # Weighted: more weight on top-k most relevant contexts
                if precision_scores:
                    precision_scores.sort(reverse=True)
                    k = min(3, len(precision_scores))
                    top_k = precision_scores[:k]
                    results["context_precision"] = round(sum(top_k) / k, 4)
                else:
                    results["context_precision"] = 0.0
            else:
                results["context_precision"] = 0.0
        except Exception:
            results["context_precision"] = 0.0

        # --- Context Recall: coverage of ground truth by contexts ---
        try:
            if contexts and ground_truth:
                gt_sentences = self._split_sentences(ground_truth)
                if not gt_sentences:
                    gt_sentences = [ground_truth]

                gt_embs = self.model.encode(gt_sentences)
                ctx_text = " ".join(contexts)
                ctx_emb = self.model.encode([ctx_text])

                recall_scores = []
                for g_emb in gt_embs:
                    sim = self._cosine_sim(g_emb, ctx_emb[0])
                    recall_scores.append(sim)

                results["context_recall"] = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
            else:
                results["context_recall"] = 0.0
        except Exception:
            results["context_recall"] = 0.0

        return results

    def compute_batch(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Compute metrics for all records in a batch."""
        scored = []
        for rec in records:
            metrics = self.compute_metrics(
                question=rec["question"],
                answer=rec["answer"],
                contexts=rec["contexts"],
                ground_truth=rec["ground_truth"],
            )
            scored.append({**rec, **metrics})
        return scored


# ---------------------------------------------------------------------------
# CNN/DailyMail data loading
# ---------------------------------------------------------------------------

def load_cnn_dailymail(
    split: str = "test",
    num_samples: int = 10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load CNN/DailyMail samples and transform into RAGAS records."""
    from datasets import load_dataset, Dataset

    print(f"Loading 'abisee/cnn_dailymail' dataset (split='{split}') …")
    ds: Dataset = load_dataset("abisee/cnn_dailymail", "3.0.0", split=split)

    # Shuffle and select a subset
    ds = ds.shuffle(seed=seed).select(range(min(num_samples, len(ds))))

    records: List[Dict[str, Any]] = []
    for idx, example in enumerate(ds):
        article: str = example["article"].strip()
        highlights: str = example["highlights"].strip()

        # --- Improved mapping for summarization evaluation ---
        # question: ask to summarize the article
        first_sentence = article.split(".")[0].strip() if article else article[:200]
        question = f"Summarize this news article: {first_sentence}"

        # answer: first paragraph as a baseline "answer"
        paragraphs = [p.strip() for p in article.split("\n") if p.strip()]
        first_para = paragraphs[0] if paragraphs else article[:500]
        answer = first_para

        # contexts: the full article (as retrieved context)
        contexts = [article]

        # ground_truth: the reference highlights
        ground_truth = highlights

        records.append({
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": ground_truth,
        })

        if idx == 0:
            print(f"\nSample record #{idx}:")
            print(f"  question    : {question[:150]}…")
            print(f"  answer      : {answer[:150]}…")
            print(f"  contexts[0] : {contexts[0][:150]}…")
            print(f"  ground_truth: {ground_truth[:150]}…")

    print(f"\nTransformed {len(records)} records from CNN/DailyMail ({split} split).")
    return records


def save_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    """Write records as a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Saved {len(records)} records to {path}")


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _sanitize(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize(v) for v in value]
    return value


def format_html_report(payload: Dict[str, Any]) -> str:
    """Format evaluation results as a self-contained HTML report."""
    summary = payload.get("summary", {})

    metric_rows = ""
    for metric_name in [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]:
        value = summary.get(metric_name)
        if value is not None:
            pct = value * 100
            color = "#22c55e" if value >= 0.7 else "#eab308" if value >= 0.4 else "#ef4444"
            metric_rows += f"""
            <tr>
                <td style="padding: 8px 16px; border-bottom: 1px solid #e5e7eb; font-weight: 500;">{metric_name}</td>
                <td style="padding: 8px 16px; border-bottom: 1px solid #e5e7eb;">
                    <div style="background: #e5e7eb; border-radius: 999px; height: 20px; width: 200px; overflow: hidden;">
                        <div style="background: {color}; height: 100%; width: {pct}%; border-radius: 999px;"></div>
                    </div>
                </td>
                <td style="padding: 8px 16px; border-bottom: 1px solid #e5e7eb; text-align: right; font-family: monospace; color: {color};">{value:.4f}</td>
            </tr>"""

    samples_html = ""
    for i, sample in enumerate(payload.get("samples", []), start=1):
        sample_metrics = ""
        for metric_name in [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        ]:
            value = sample.get(metric_name)
            if value is not None:
                sample_metrics += f"<tr><td style='padding:4px 12px;border-bottom:1px solid #f3f4f6;'>{metric_name}</td><td style='padding:4px 12px;border-bottom:1px solid #f3f4f6;text-align:right;font-family:monospace;'>{value:.4f}</td></tr>"

        q = sample.get("question", "")
        a = sample.get("answer", "")
        gt = sample.get("ground_truth", "")
        # Truncate for display
        q_display = q[:200] + "..." if len(q) > 200 else q
        a_display = a[:200] + "..." if len(a) > 200 else a
        gt_display = gt[:200] + "..." if len(gt) > 200 else gt

        samples_html += f"""
        <div style="background:#f9fafb;border:1px solid #e5e7eb;border-radius:8px;padding:16px;margin-bottom:16px;">
            <h4 style="margin:0 0 8px 0;color:#111827;">Sample #{i}</h4>
            <p style="margin:4px 0;font-size:13px;"><strong>Q:</strong> {q_display}</p>
            <p style="margin:4px 0;font-size:13px;"><strong>A:</strong> {a_display}</p>
            <p style="margin:4px 0;font-size:13px;"><strong>GT:</strong> {gt_display}</p>
            <table style="width:100%;border-collapse:collapse;margin-top:8px;font-size:13px;">{sample_metrics or '<tr><td colspan="2" style="padding:8px 12px;text-align:center;color:#9ca3af;font-style:italic;">No scores available</td></tr>'}</table>
        </div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAGAS Evaluation Report - CNN/DailyMail</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f3f4f6; margin: 0; padding: 20px; color: #1f2937; }}
        .container {{ max-width: 900px; margin: 0 auto; }}
        .card {{ background: white; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); padding: 24px; margin-bottom: 20px; }}
        h1 {{ margin: 0 0 4px 0; font-size: 24px; }}
        .meta {{ color: #6b7280; font-size: 13px; margin-bottom: 16px; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th {{ text-align: left; padding: 8px 16px; border-bottom: 2px solid #e5e7eb; font-size: 13px; text-transform: uppercase; letter-spacing: 0.5px; color: #6b7280; }}
        .score-badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="card">
            <h1>RAGAS Evaluation Report</h1>
            <div class="meta">
                <div>Dataset: CNN/DailyMail ({payload.get('split', 'test')} split)</div>
                <div>Generated: {payload.get('generated_at', 'N/A')}</div>
                <div>Samples: {summary.get('rows', 0)}</div>
                <div>Method: {"OpenAI API" if payload.get("used_api") else "Local embeddings (sentence-transformers)"}</div>
            </div>
            <h3>Aggregate Scores</h3>
            <table>
                <thead><tr><th>Metric</th><th>Score</th><th style="text-align:right;">Value</th></tr></thead>
                <tbody>{metric_rows or '<tr><td colspan="3" style="padding: 16px; text-align: center; color: #9ca3af;">No metric scores available.</td></tr>'}</tbody>
            </table>
        </div>
        <div class="card">
            <h3>Per-Sample Breakdown</h3>
            {samples_html}
        </div>
    </div>
</body>
</html>"""


def format_markdown_report(payload: Dict[str, Any]) -> str:
    """Format evaluation results as Markdown."""
    lines = []
    lines.append("# RAGAS Evaluation Report — CNN/DailyMail")
    lines.append("")
    lines.append(f"- **Generated:** {payload.get('generated_at', 'N/A')}")
    lines.append(f"- **Dataset split:** {payload.get('split', 'test')}")
    lines.append(f"- **Method:** {'OpenAI API' if payload.get('used_api') else 'Local embeddings'}")
    lines.append("")

    summary = payload.get("summary", {})
    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Average Score |")
    lines.append("|--------|--------------:|")
    for metric_name in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        value = summary.get(metric_name)
        if value is not None:
            lines.append(f"| {metric_name} | {value:.4f} |")
    lines.append("")
    lines.append(f"**Total samples:** {summary.get('rows', 0)}")
    lines.append("")

    samples = payload.get("samples", [])
    if samples:
        lines.append("## Per-Sample Scores")
        lines.append("")
        for i, sample in enumerate(samples, start=1):
            lines.append(f"### Sample #{i}")
            lines.append("")
            lines.append(f"- **Question:** {sample.get('question', 'N/A')[:200]}")
            lines.append(f"- **Answer:** {sample.get('answer', 'N/A')[:200]}")
            lines.append(f"- **Ground Truth:** {sample.get('ground_truth', 'N/A')[:200]}")
            lines.append("")
            lines.append("| Metric | Score |")
            lines.append("|--------|------:|")
            for metric_name in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
                value = sample.get(metric_name)
                if value is not None:
                    lines.append(f"| {metric_name} | {value:.4f} |")
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main evaluation pipeline
# ---------------------------------------------------------------------------

def run_local_evaluation(
    records: List[Dict[str, Any]],
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run evaluation using local sentence-transformers."""
    print("Using local embeddings (sentence-transformers) for metric computation.")
    evaluator = LocalRagasEvaluator()
    scored_samples = evaluator.compute_batch(records)

    # Aggregate scores
    metric_names = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    summary = {"rows": len(scored_samples)}
    for metric in metric_names:
        values = [s.get(metric, 0) or 0 for s in scored_samples]
        if values:
            summary[metric] = round(sum(values) / len(values), 4)

    if verbose:
        print("\n" + "=" * 60)
        print("PER-SAMPLE BREAKDOWN")
        print("=" * 60)
        for i, sample in enumerate(scored_samples, start=1):
            print(f"\n--- Sample #{i} ---")
            print(f"  Question   : {sample.get('question', 'N/A')[:80]}...")
            print(f"  Faithfulness    : {sample.get('faithfulness', 'N/A')}")
            print(f"  Answer Relevancy: {sample.get('answer_relevancy', 'N/A')}")
            print(f"  Context Precision: {sample.get('context_precision', 'N/A')}")
            print(f"  Context Recall  : {sample.get('context_recall', 'N/A')}")

    return {
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "split": None,
        "used_api": False,
        "summary": summary,
        "samples": _sanitize(scored_samples),
    }


def run_api_evaluation(
    records: List[Dict[str, Any]],
    judge_model: str,
    embedding_model: str,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run evaluation using OpenAI API via RAGAS."""
    # Import and use the existing ragas_eval module
    from evaluation.ragas_eval import run_evaluation as ragas_run_evaluation

    import tempfile
    tmp_jsonl = Path(tempfile.mkstemp(suffix=".jsonl", prefix="cnn_dailymail_")[1])
    try:
        save_jsonl(records, tmp_jsonl)
        payload = ragas_run_evaluation(
            input_path=tmp_jsonl,
            output_path=_HERE / "reports" / "cnn_dailymail_api_result.json",
            judge_model=judge_model,
            embedding_model=embedding_model,
            export_format="json",
            verbose=verbose,
        )
        payload["used_api"] = True
        return payload
    finally:
        try:
            tmp_jsonl.unlink(missing_ok=True)
        except Exception:
            pass


def generate_report(
    payload: Dict[str, Any],
    output_path: Path,
    export_format: str,
) -> None:
    """Generate the report in the desired format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if export_format == "html":
        html_path = output_path.with_suffix(".html")
        html_content = format_html_report(payload)
        with html_path.open("w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"HTML report saved: {html_path}")

    elif export_format == "markdown":
        md_path = output_path.with_suffix(".md")
        md_content = format_markdown_report(payload)
        with md_path.open("w", encoding="utf-8") as f:
            f.write(md_content)
        print(f"Markdown report saved: {md_path}")

    elif export_format == "json":
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"JSON report saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run RAGAS evaluation on the CNN/DailyMail dataset."
    )
    parser.add_argument(
        "--samples", type=int, default=10,
        help="Number of samples to evaluate (default: 10)",
    )
    parser.add_argument(
        "--split", default="test", choices=["train", "validation", "test"],
        help="Dataset split (default: test)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--api", action="store_true",
        help="Use OpenAI API instead of local embeddings",
    )
    parser.add_argument(
        "--judge-model", default="gpt-4o-mini",
        help="OpenAI judge model (default: gpt-4o-mini, used with --api)",
    )
    parser.add_argument(
        "--embedding-model", default="text-embedding-3-small",
        help="OpenAI embedding model (default: text-embedding-3-small, used with --api)",
    )
    parser.add_argument(
        "--format", default="html", choices=["json", "markdown", "html"],
        help="Output format (default: html)",
    )
    parser.add_argument(
        "--output",
        default=str(_HERE / "reports" / "cnn_dailymail_report"),
        help="Output path (default: evaluation/reports/cnn_dailymail_report.<format>)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print per-sample breakdown to stdout",
    )
    args = parser.parse_args()

    # Step 1: Load dataset
    records = load_cnn_dailymail(
        split=args.split,
        num_samples=args.samples,
        seed=args.seed,
    )

    if not records:
        print("No records loaded. Exiting.")
        sys.exit(1)

    # Step 2: Run evaluation
    use_api = args.api and os.getenv("OPENAI_API_KEY", "").strip()
    if use_api:
        print("Using OpenAI API for evaluation...")
        payload = run_api_evaluation(
            records=records,
            judge_model=args.judge_model,
            embedding_model=args.embedding_model,
            verbose=args.verbose,
        )
    else:
        if args.api and not os.getenv("OPENAI_API_KEY"):
            print("⚠️  OPENAI_API_KEY not set. Falling back to local evaluation.")
        print("Using local evaluation with sentence-transformers embeddings...")
        payload = run_local_evaluation(
            records=records,
            verbose=args.verbose,
        )

    payload["split"] = args.split
    payload["generated_at"] = __import__("datetime").datetime.utcnow().isoformat() + "Z"

    # Step 3: Generate report
    output_path = Path(args.output)
    generate_report(payload, output_path, args.format)

    # Step 4: Print summary
    print("\n" + "=" * 60)
    print("CNN/DailyMail RAGAS Evaluation Complete")
    print("=" * 60)
    summary = payload.get("summary", {})
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        val = summary.get(metric)
        if val is not None:
            print(f"  {metric:25s}: {val:.4f}")
    print(f"  {'samples':25s}: {summary.get('rows', 0)}")
    print(f"  {'split':25s}: {args.split}")
    print()

    final_path = output_path.with_suffix(f".{args.format}")
    print(f"📄 Report: {final_path.resolve()}")


if __name__ == "__main__":
    main()

