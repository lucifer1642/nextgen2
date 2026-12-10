export interface User {
  id: number;
  email: string;
  full_name: string;
  role: "Administrator" | "Verification Officer" | "Reviewer";
  is_active?: boolean;
  created_at?: string;
}

export interface ExtractedField {
  id: number;
  field_name: string;
  original_value: string | null;
  corrected_value: string | null;
  confidence: number;
  is_corrected: number | boolean;
}

export interface MRZCheckDigit {
  expected: string;
  computed: string;
  valid: boolean;
}

export interface MRZResult {
  applicable: boolean;
  mrz_detected: boolean;
  format: string | null;
  raw_lines: string[];
  parsed_fields: Record<string, string | null>;
  check_digits: Record<string, MRZCheckDigit>;
  all_check_digits_valid: boolean;
  ocr_cross_check: Record<string, boolean>;
  note: string;
}

export interface SuspiciousRegion {
  bbox: number[];
  area_ratio: number;
  region_anomaly_score: number;
  reason: string;
}

export interface AnomalyResult {
  anomaly_score: number;
  confidence: number;
  suspicious_regions: SuspiciousRegion[];
  has_heatmap: boolean;
  model_version: string;
  limitations: string;
}

export interface EvidenceItem {
  source: string;
  status: "PASS" | "WARN" | "FAIL";
  detail: string;
}

export interface VerificationCase {
  id: number;
  case_code: string;
  file_uuid: string;
  original_filename: string;
  mime_type: string;
  document_category: string;
  verification_status:
    | "REVIEW READY"
    | "MANUAL REVIEW REQUIRED"
    | "INSUFFICIENT IMAGE QUALITY"
    | "UNSUPPORTED DOCUMENT"
    | "PROCESSING ERROR";
  overall_confidence: number;
  processing_time_ms: number;
  review_status: string;
  quality: {
    quality_ok: boolean;
    quality_issues: string[];
    metrics: Record<string, number>;
  };
  consistency_checks: Record<string, unknown>;
  evidence: EvidenceItem[];
  limitations: string;
  extracted_fields: ExtractedField[];
  mrz: MRZResult;
  anomaly: AnomalyResult;
  ai_predictions: Array<{
    model_name: string;
    model_version: string;
    prediction_label: string;
    confidence: number;
  }>;
  reviews: Array<{
    id: number;
    decision: string;
    notes: string | null;
    reviewer_name: string;
    created_at: string;
  }>;
  created_at: string;
  updated_at: string;
}

export interface DashboardSummary {
  total_processed: number;
  awaiting_review: number;
  completed_screenings: number;
  processing_errors: number;
  avg_processing_time_ms: number;
  category_distribution: Array<{ name: string; value: number }>;
  status_distribution: Array<{ name: string; value: number }>;
  daily_activity: Array<{ date: string; count: number }>;
  recent_cases: Array<{
    case_code: string;
    document_category: string;
    verification_status: string;
    review_status: string;
    overall_confidence: number;
    processing_time_ms: number;
    created_at: string;
    original_filename: string;
  }>;
}
