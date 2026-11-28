from pathlib import Path
from typing import Dict, List, Tuple, Union
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

DEFAULT_TRAINING_DATA: List[Tuple[str, str]] = [
    ("Summarize the methodology section of this document.", "text"),
    ("What are the key findings reported in the conclusion?", "text"),
    ("Explain how the evidence sufficiency loop works in text.", "text"),
    ("What parameters were used for chunk size and overlap?", "text"),
    ("Define reciprocal rank fusion according to the paper.", "text"),
    ("List all limitations mentioned by the authors.", "text"),
    ("What database and embedding dimensions are specified?", "text"),
    ("How many pages does this specification contain?", "text"),
    ("What is the purpose of the evaluator node?", "text"),
    ("Summarize section 2 on retrieval orchestration.", "text"),
    ("What does the text say about latency and memory usage?", "text"),
    ("Which evaluation metrics are proposed for text retrieval?", "text"),
    ("Find the diagram that shows the authentication flow.", "visual"),
    ("Show me all diagrams related to databases.", "visual"),
    ("Locate the flowchart illustrating the LangGraph router.", "visual"),
    ("Find the chart comparing model accuracy.", "visual"),
    ("Which page has the system architecture diagram?", "visual"),
    ("Show the figure depicting the ingestion pipeline.", "visual"),
    ("Find the screenshot of the user interface.", "visual"),
    ("Retrieve the illustration of the vector index.", "visual"),
    ("Are there any bar charts or plots in this PDF?", "visual"),
    ("Show me the diagram on page 1.", "visual"),
    ("Find the visual workflow of the agent.", "visual"),
    ("Locate the network topology figure.", "visual"),
    ("Explain this system architecture diagram using the document text.", "multimodal"),
    ("Compare the architecture on page 1 with page 2.", "multimodal"),
    ("The diagram shows three services. What does the document say about each?", "multimodal"),
    ("Explain this chart using the information in the paper.", "multimodal"),
    ("How does the flowchart relate to the sufficiency loop described in text?", "multimodal"),
    ("Compare the two diagrams and summarize their differences.", "multimodal"),
    ("Find the diagram that best supports your explanation of hybrid search.", "multimodal"),
    ("Walk through the visual pipeline and explain each component from the spec.", "multimodal"),
    ("What architectural changes appear between figure 1 and figure 2?", "multimodal"),
    ("Does the diagram match the description in section 1?", "multimodal"),
    ("Analyze the chart metrics and explain why performance improved.", "multimodal"),
    ("Show the routing diagram and explain how queries are classified.", "multimodal"),
]


class QueryRouter:
    def __init__(self, confidence_threshold: float = 0.50):
        self.confidence_threshold = confidence_threshold
        self.pipeline: Pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
                ("clf", LogisticRegression(max_iter=1000, C=2.0)),
            ]
        )
        self.is_trained = False

    def train(self, data: List[Tuple[str, str]] = DEFAULT_TRAINING_DATA):
        queries = [q for q, _ in data]
        labels = [label for _, label in data]
        self.pipeline.fit(queries, labels)
        self.is_trained = True

    def predict(self, query: str) -> Dict[str, Union[str, float, Dict[str, float]]]:
        if not self.is_trained:
            raise RuntimeError("QueryRouter must be trained or loaded before prediction.")

        probs = self.pipeline.predict_proba([query])[0]
        classes = self.pipeline.classes_
        prob_map = {str(cls): round(float(p), 4) for cls, p in zip(classes, probs)}

        best_idx = int(probs.argmax())
        predicted_route = str(classes[best_idx])
        confidence = float(probs[best_idx])

        final_route = (
            predicted_route if confidence >= self.confidence_threshold else "multimodal"
        )

        return {
            "route": final_route,
            "raw_prediction": predicted_route,
            "confidence": round(confidence, 4),
            "probabilities": prob_map,
        }

    def save(self, path: Union[str, Path] = "artifacts/classifier/query_router.joblib"):
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "confidence_threshold": self.confidence_threshold,
            },
            out_path,
        )

    def load(self, path: Union[str, Path] = "artifacts/classifier/query_router.joblib"):
        data = joblib.load(path)
        self.pipeline = data["pipeline"]
        self.confidence_threshold = data["confidence_threshold"]
        self.is_trained = True