import asyncio
import io
import json
import unittest
from types import SimpleNamespace
from unittest import mock

import requests
from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import Response

from api import main, recommendation
from api.predict import InvalidImageError, NoSuitablePredictionError

CLASSIFIED_RESULT = {
    "crop": "Rice",
    "overall_accuracy": "91.0%",
    "status": "diseased",
    "top_label": "Rice_Brown_Spot",
    "detections": {"disease": {
        "label": "Rice Brown Spot", "detail": "Rice Brown Spot",
        "confidence": "91%", "confidence_raw": 91,
    }},
}


def run_middleware(call_next):
    request = Request({"type": "http", "method": "POST", "path": "/predict",
                       "query_string": b"", "headers": []})
    with unittest.TestCase().assertLogs("ani.timing", level="INFO") as logs:
        try:
            asyncio.run(main.log_predict_timing(request, call_next))
        except RuntimeError:
            pass
    assert len(logs.output) == 1, logs.output
    line = logs.records[0].getMessage()
    assert line.startswith("PREDICT_TIMING ")
    return json.loads(line.removeprefix("PREDICT_TIMING "))


def call_predict(image_bytes=b"jpeg-bytes"):
    timing = dict.fromkeys(main.PREDICT_TIMING_FIELDS)
    request = SimpleNamespace(
        state=SimpleNamespace(timing=timing),
        app=SimpleNamespace(state=SimpleNamespace(collection=mock.MagicMock())),
    )
    upload = SimpleNamespace(file=io.BytesIO(image_bytes), content_type="image/jpeg", filename="x.jpg")
    try:
        result = main.predict(request=request, file=upload, location="Philippines",
                              scan_mode="disease", selected_crop="Rice", account={"user_id": "u1"})
    except HTTPException as exc:
        return exc, timing
    return result, timing


class MiddlewareTests(unittest.TestCase):
    def test_logs_one_line_with_fixed_fields_and_no_user_data(self):
        async def call_next(request):
            return Response(status_code=422)

        line = run_middleware(call_next)
        self.assertEqual(set(line), set(main.PREDICT_TIMING_FIELDS))
        self.assertEqual(line["status_code"], 422)
        self.assertEqual(line["outcome"], "error")  # handler never set one (e.g. bad scan_mode)
        self.assertIsNone(line["scan_id"])

    def test_unhandled_exception_still_logs_as_error_500(self):
        async def call_next(request):
            raise RuntimeError("couchbase down")

        line = run_middleware(call_next)
        self.assertEqual((line["outcome"], line["status_code"]), ("error", 500))
        self.assertIsNotNone(line["request_ms"])


class HandlerTests(unittest.TestCase):
    def test_invalid_image_keeps_response_and_sets_outcome(self):
        with mock.patch.object(main, "run_prediction", side_effect=InvalidImageError("bad image")):
            exc, timing = call_predict()
        self.assertEqual((exc.status_code, exc.detail), (422, "bad image"))
        self.assertEqual(timing["outcome"], "invalid_image")
        self.assertIsNotNone(timing["final_upsert_ms"])
        self.assertIsNotNone(timing["scan_id"])

    def test_rejection_keeps_reason_code(self):
        with mock.patch.object(main, "run_prediction", side_effect=NoSuitablePredictionError("LOW_CONFIDENCE")):
            exc, timing = call_predict()
        self.assertEqual((exc.status_code, exc.detail), (422, "LOW_CONFIDENCE"))
        self.assertEqual(timing["outcome"], "rejected:LOW_CONFIDENCE")

    def test_too_large_logs_without_scan_id(self):
        exc, timing = call_predict(b"x" * (main.MAX_IMAGE_BYTES + 1))
        self.assertEqual(exc.status_code, 413)
        self.assertEqual(timing["outcome"], "too_large")
        self.assertIsNone(timing["scan_id"])

    def test_classified_with_ollama_down_records_fallback(self):
        with mock.patch.object(main, "run_prediction", return_value=dict(CLASSIFIED_RESULT)), \
                mock.patch.object(recommendation, "get_recommendation",
                                  side_effect=requests.ConnectionError("refused")):
            result, timing = call_predict()
        self.assertEqual(result["recommendations"]["disease"]["action"],
                         "Consult your local agricultural officer")
        self.assertEqual(timing["outcome"], "classified")
        self.assertEqual(timing["advice"], "fallback:ConnectionError")
        self.assertIsNotNone(timing["advice_ms"])


if __name__ == "__main__":
    unittest.main()
