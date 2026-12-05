from dataclasses import dataclass
from pathlib import Path
import re
import pandas as pd

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "get", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on",
    "or", "the", "to", "what", "when", "which", "who", "will", "with", "you", "your",
}


@dataclass
class PolicyChunk:
    source_file: str
    chunk_id: int
    text: str


@dataclass
class PolicyAnswer:
    question: str
    answered: bool
    answer: str
    source_file: str | None
    score: float


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


class PolicyRAGAssistant:
    def __init__(self, policies_dir: Path = Path("data/policies"), chunk_size: int = 45, overlap: int = 12) -> None:
        self.chunks: list[PolicyChunk] = []
        self._load_policies(policies_dir, chunk_size=chunk_size, overlap=overlap)

    def _load_policies(self, policies_dir: Path, chunk_size: int, overlap: int) -> None:
        if not policies_dir.exists():
            return
        step = max(1, chunk_size - overlap)
        for path in sorted(policies_dir.glob("*.txt")):
            raw_text = path.read_text(encoding="utf-8").strip()
            words = raw_text.split()
            cid = 0
            for start in range(0, len(words), step):
                piece = " ".join(words[start : start + chunk_size]).strip()
                if piece:
                    self.chunks.append(PolicyChunk(source_file=path.name, chunk_id=cid, text=piece))
                    cid += 1
                if start + chunk_size >= len(words):
                    break

    def answer_question(self, question: str, min_score: float = 0.14) -> PolicyAnswer:
        q_tokens = _tokenize(question)
        if not q_tokens or not self.chunks:
            return PolicyAnswer(
                question=question,
                answered=False,
                answer="Not covered in available Tata Play policy documents.",
                source_file=None,
                score=0.0,
            )

        best_chunk: PolicyChunk | None = None
        best_score = 0.0

        for chunk in self.chunks:
            c_tokens = _tokenize(chunk.text)
            if not c_tokens:
                continue
            overlap_cnt = len(q_tokens & c_tokens)
            # Coverage of question terms + slight Jaccard balance
            score = 0.75 * (overlap_cnt / len(q_tokens)) + 0.25 * (
                overlap_cnt / len(q_tokens | c_tokens)
            )
            if score > best_score:
                best_score = score
                best_chunk = chunk

        if best_chunk is None or best_score < min_score:
            return PolicyAnswer(
                question=question,
                answered=False,
                answer="I could not find this topic in the Tata Play policy documents; please verify with a supervisor.",
                source_file=None,
                score=round(best_score, 4),
            )

        return PolicyAnswer(
            question=question,
            answered=True,
            answer=f"{best_chunk.text}",
            source_file=best_chunk.source_file,
            score=round(best_score, 4),
        )


def evaluate_policy_rag(eval_path: Path = Path("data/raw/policy_eval.csv")) -> pd.DataFrame:
    rag = PolicyRAGAssistant()
    eval_df = pd.read_csv(eval_path)
    records = []
    for _, row in eval_df.iterrows():
        q = str(row["question"])
        expected_file = "" if pd.isna(row.get("expected_file")) else str(row["expected_file"]).strip()
        expected_fact = "" if pd.isna(row.get("expected_fact")) else str(row["expected_fact"]).strip()
        ans = rag.answer_question(q)

        if expected_file == "":
            passed = not ans.answered
        else:
            fact_ok = (expected_fact.lower() in ans.answer.lower()) if expected_fact else True
            passed = ans.answered and (ans.source_file == expected_file) and fact_ok

        records.append(
            {
                "question": q,
                "expected_file": expected_file or "<NONE>",
                "retrieved_file": ans.source_file or "<ABSTAIN>",
                "answered": ans.answered,
                "score": ans.score,
                "passed": passed,
            }
        )
    return pd.DataFrame(records)


if __name__ == "__main__":
    results_df = evaluate_policy_rag()
    print(f"Policy eval pass rate: {results_df['passed'].mean():.2%} ({results_df['passed'].sum()}/{len(results_df)})")
