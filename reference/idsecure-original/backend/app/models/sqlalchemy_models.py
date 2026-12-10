"""
IDSecure AI — SQLAlchemy ORM Models for PostgreSQL & Alembic Migrations
Defines all 14 tables with primary keys, foreign keys, indexes, and timestamps.
"""

from datetime import datetime, timezone

try:
    from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
    from sqlalchemy.orm import declarative_base, relationship

    Base = declarative_base()

    def utcnow():
        return datetime.now(timezone.utc)

    class Role(Base):
        __tablename__ = "roles"
        id = Column(Integer, primary_key=True, index=True)
        name = Column(String(64), unique=True, nullable=False)
        description = Column(Text)

    class Permission(Base):
        __tablename__ = "permissions"
        id = Column(Integer, primary_key=True, index=True)
        code = Column(String(64), unique=True, nullable=False)
        description = Column(Text)

    class User(Base):
        __tablename__ = "users"
        id = Column(Integer, primary_key=True, index=True)
        email = Column(String(255), unique=True, nullable=False, index=True)
        full_name = Column(String(255), nullable=False)
        password_hash = Column(String(255), nullable=False)
        role_id = Column(Integer, ForeignKey("roles.id"), nullable=False)
        is_active = Column(Boolean, default=True, nullable=False)
        created_at = Column(DateTime, default=utcnow, nullable=False)
        role = relationship("Role")

    class Document(Base):
        __tablename__ = "documents"
        id = Column(Integer, primary_key=True, index=True)
        file_uuid = Column(String(64), unique=True, nullable=False)
        original_filename = Column(String(255), nullable=False)
        mime_type = Column(String(64), nullable=False)
        file_size_bytes = Column(Integer, nullable=False)
        sha256_hash = Column(String(64), nullable=False)
        storage_path = Column(Text, nullable=False)
        uploaded_by = Column(Integer, ForeignKey("users.id"))
        created_at = Column(DateTime, default=utcnow, nullable=False)

    class VerificationCase(Base):
        __tablename__ = "verification_cases"
        id = Column(Integer, primary_key=True, index=True)
        case_code = Column(String(64), unique=True, nullable=False, index=True)
        document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
        created_by = Column(Integer, ForeignKey("users.id"))
        document_category = Column(String(64), nullable=False, index=True)
        verification_status = Column(String(64), nullable=False, index=True)
        overall_confidence = Column(Float, nullable=False)
        processing_time_ms = Column(Float, nullable=False)
        quality_json = Column(Text, nullable=False)
        consistency_json = Column(Text, nullable=False)
        evidence_json = Column(Text, nullable=False)
        limitations = Column(Text, nullable=False)
        review_status = Column(String(32), default="PENDING", nullable=False)
        created_at = Column(DateTime, default=utcnow, nullable=False)
        updated_at = Column(DateTime, default=utcnow, nullable=False)

    class ExtractedField(Base):
        __tablename__ = "extracted_fields"
        id = Column(Integer, primary_key=True, index=True)
        case_id = Column(Integer, ForeignKey("verification_cases.id", ondelete="CASCADE"), nullable=False)
        field_name = Column(String(64), nullable=False)
        original_value = Column(Text)
        corrected_value = Column(Text)
        confidence = Column(Float, nullable=False)
        bbox_json = Column(Text)
        is_corrected = Column(Boolean, default=False, nullable=False)
        corrected_by = Column(Integer, ForeignKey("users.id"))
        updated_at = Column(DateTime, default=utcnow, nullable=False)

    class MRZResult(Base):
        __tablename__ = "mrz_results"
        id = Column(Integer, primary_key=True, index=True)
        case_id = Column(Integer, ForeignKey("verification_cases.id", ondelete="CASCADE"), nullable=False)
        applicable = Column(Boolean, nullable=False)
        mrz_detected = Column(Boolean, nullable=False)
        mrz_format = Column(String(16))
        raw_lines_json = Column(Text)
        parsed_fields_json = Column(Text)
        check_digits_json = Column(Text)
        all_valid = Column(Boolean, default=False, nullable=False)
        ocr_cross_check_json = Column(Text)
        note = Column(Text)

    class AIPrediction(Base):
        __tablename__ = "ai_predictions"
        id = Column(Integer, primary_key=True, index=True)
        case_id = Column(Integer, ForeignKey("verification_cases.id", ondelete="CASCADE"), nullable=False)
        model_name = Column(String(128), nullable=False)
        model_version = Column(String(128), nullable=False)
        prediction_label = Column(String(64), nullable=False)
        confidence = Column(Float, nullable=False)
        raw_output_json = Column(Text, nullable=False)
        created_at = Column(DateTime, default=utcnow, nullable=False)

    class AnomalyResult(Base):
        __tablename__ = "anomaly_results"
        id = Column(Integer, primary_key=True, index=True)
        case_id = Column(Integer, ForeignKey("verification_cases.id", ondelete="CASCADE"), nullable=False)
        anomaly_score = Column(Float, nullable=False)
        confidence = Column(Float, nullable=False)
        suspicious_regions_json = Column(Text, nullable=False)
        heatmap_path = Column(Text)
        model_version = Column(String(128), nullable=False)
        limitations = Column(Text, nullable=False)

    class OfficerReview(Base):
        __tablename__ = "officer_reviews"
        id = Column(Integer, primary_key=True, index=True)
        case_id = Column(Integer, ForeignKey("verification_cases.id", ondelete="CASCADE"), nullable=False)
        reviewer_id = Column(Integer, ForeignKey("users.id"), nullable=False)
        decision = Column(String(64), nullable=False)
        notes = Column(Text)
        corrections_json = Column(Text)
        created_at = Column(DateTime, default=utcnow, nullable=False)

    class AuditLog(Base):
        __tablename__ = "audit_logs"
        id = Column(Integer, primary_key=True, index=True)
        user_id = Column(Integer, ForeignKey("users.id"))
        user_email = Column(String(255))
        action = Column(String(128), nullable=False)
        resource_type = Column(String(64), nullable=False)
        resource_id = Column(String(64))
        details = Column(Text)
        ip_address = Column(String(64))
        created_at = Column(DateTime, default=utcnow, nullable=False, index=True)

    class ModelVersion(Base):
        __tablename__ = "model_versions"
        id = Column(Integer, primary_key=True, index=True)
        model_name = Column(String(128), nullable=False)
        version = Column(String(64), nullable=False)
        dataset_version = Column(String(64), nullable=False)
        val_score = Column(Float)
        test_score = Column(Float)
        avg_inference_ms = Column(Float)
        status = Column(String(32), nullable=False)
        last_trained_at = Column(DateTime, default=utcnow, nullable=False)

    class DatasetVersion(Base):
        __tablename__ = "dataset_versions"
        id = Column(Integer, primary_key=True, index=True)
        name = Column(String(128), nullable=False)
        version = Column(String(64), nullable=False)
        total_images = Column(Integer, nullable=False)
        splits_summary = Column(Text, nullable=False)
        created_at = Column(DateTime, default=utcnow, nullable=False)

    class SystemSetting(Base):
        __tablename__ = "system_settings"
        key = Column(String(64), primary_key=True)
        value = Column(Text, nullable=False)
        updated_at = Column(DateTime, default=utcnow, nullable=False)

except ImportError:
    Base = None
