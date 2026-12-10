"""
IDSecure AI — Celery + Redis Background Worker
Used for asynchronous document screening when Redis is running;
API falls back to direct execution when Redis is unavailable in local dev.
"""

from backend.app.core.config import REDIS_URL

try:
    from celery import Celery

    celery_app = Celery("idsecure_ai", broker=REDIS_URL, backend=REDIS_URL)
    celery_app.conf.update(task_serializer="json", result_serializer="json", accept_content=["json"])

    @celery_app.task(name="idsecure.process_document_task")
    def process_document_task(image_path: str, heatmap_path: str):
        from ai_engine.inference.pipeline import IDSecurePipeline
        pipeline = IDSecurePipeline()
        return pipeline.process_image_file(image_path, heatmap_output_path=heatmap_path)

except ImportError:
    celery_app = None
