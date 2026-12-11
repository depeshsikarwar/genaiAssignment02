"""Generate a realistic 10-page rasterized scanned PDF and page images.

All text is rendered into bitmap PNG images (with slight paper tint, scan border,
repeating headers/footers, page numbers, and occasional duplicate stamps) and then
embedded into a PDF as images with zero selectable text layer.
"""

from pathlib import Path
from typing import List, Dict
import random

import pymupdf
from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PAGES_DIR = DATA_DIR / "sample_pages"
PDF_PATH = DATA_DIR / "sample_scanned_handbook.pdf"

FONT_REGULAR = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_MONO = "/System/Library/Fonts/Supplemental/Andale Mono.ttf"


PAGES_CONTENT: List[Dict] = [
    {
        "page": 1,
        "section": "1. Incident Severity Classification & Response SLAs",
        "paragraphs": [
            "AetherCloud categorizes production incidents into four severity tiers based on customer blast radius and data integrity risk. Every on-call engineer must assign a severity label within 10 minutes of alert acknowledgment.",
            "SEV-1 (Critical Outage): Complete unavailability of core authentication, payment checkout, or primary API gateway affecting more than 25 percent of active tenants. Initial acknowledgment SLA is 5 minutes, executive status update every 30 minutes, and mandatory war-room bridge on channel #inc-sev1.",
            "SEV-2 (Major Degradation): Partial service degradation, elevated 5xx error rates above 3 percent, or regional latency exceeding 2,500 ms for at least 10 minutes. Initial acknowledgment SLA is 15 minutes with hourly stakeholder updates.",
            "SEV-3 (Minor Issue) and SEV-4 (Low Priority): Non-blocking UI defects, single-tenant configuration warnings, or scheduled batch delays with automatic retry. SEV-3 requires triage within 4 business hours; SEV-4 is queued into the next sprint backlog.",
        ],
        "duplicate_stamp": True,
    },
    {
        "page": 2,
        "section": "2. Escalation Matrix & On-Call Handover Protocol",
        "paragraphs": [
            "When a SEV-1 or SEV-2 incident remains unmitigated after 45 minutes, the Incident Commander must page the Secondary Domain Lead and notify the VP of Infrastructure. Escalation paging uses PagerDuty policy PD-CORE-911.",
            "During shift handovers at 08:00 UTC and 20:00 UTC, the outgoing primary responder must complete the Handover Checklist HC-12. Active alerts, silenced monitors, and pending hotfix rollbacks must be logged in the Incident Ledger before signing off.",
            "Unauthorized silencing of Tier-1 production alerts without a linked Jira ticket and explicit written approval from the Site Reliability Lead is strictly prohibited and triggers an automatic compliance audit.",
        ],
        "duplicate_stamp": False,
    },
    {
        "page": 3,
        "section": "3. API Gateway Error Codes & Diagnostic Runbook",
        "paragraphs": [
            "Error ERR-4291 (Token Bucket Exhaustion): Occurs when an upstream tenant exceeds 1,200 requests per minute on the /v2/infer endpoint or when Redis rate-limiter shard synchronization drifts beyond 400 milliseconds. Immediate mitigation: verify Redis cluster lag using command 'acli rate-limit status --shard all' and temporarily raise burst quota with flag '--burst-override 1800' for Enterprise tier accounts.",
            "Error ERR-5038 (Upstream mTLS Handshake Timeout): Triggered when service-mesh Envoy sidecars fail to renew short-lived X.509 workload certificates from Spire Agent within 1,500 ms. Engineers must inspect pod clock skew and restart the spire-agent DaemonSet only in the affected availability zone.",
            "Error ERR-4019 (JWT Key Rotation Mismatch): Happens when an edge node caches a retired JWK public key older than 24 hours. Force cache invalidation via 'acli auth flush-jwks --edge-global'.",
        ],
        "duplicate_stamp": True,
    },
    {
        "page": 4,
        "section": "4. Database Failover & Disaster Recovery (DR-204)",
        "paragraphs": [
            "Primary PostgreSQL clusters run in active-standby synchronous replication across us-east-1a and us-east-1b with a Recovery Point Objective (RPO) of 0 seconds and a Recovery Time Objective (RTO) of 120 seconds.",
            "Procedure DR-204 (Cross-Region Promotion): If the primary region suffers an unrecoverable control-plane outage lasting more than 5 minutes, execute 'pg-promote --cluster prod-ledger --target us-west-2 --fence-old-primary'. The '--fence-old-primary' flag revokes write leases in the failed region to prevent split-brain corruption.",
            "After promotion under DR-204, read-replicas must be re-pointed via Consul service tag 'ledger-ro-v3', and automated backups must be verified by running a checksum restore drill on staging within 24 hours.",
        ],
        "duplicate_stamp": False,
    },
    {
        "page": 5,
        "section": "5. Secret Management & Credential Rotation (ROT-90)",
        "paragraphs": [
            "Policy ROT-90 mandates that all production database passwords, API signing keys, and third-party webhook secrets rotate automatically every 90 days through HashiCorp Vault dynamic secrets engines.",
            "Emergency Revocation: If a developer accidentally commits a secret or an IAM token is suspected of exposure, run 'vault-revoke --lease-prefix prod/' within 15 minutes of detection and open a Security Incident under tag SEC-LEAK.",
            "Static long-lived AWS access keys are banned in production workloads. Services running on Kubernetes must authenticate exclusively through OIDC workload identity federation (IAM-MFA-07 for human console breaks-glass access).",
        ],
        "duplicate_stamp": False,
    },
    {
        "page": 6,
        "section": "6. Deployment Windows, Canary Rollouts & Rollback Rules",
        "paragraphs": [
            "Production deployments follow a mandatory progressive canary schedule: 5 percent traffic for 15 minutes, 25 percent for 30 minutes, and 100 percent rollout only if error budget burn stays below 0.5 percent.",
            "Friday Freeze Policy: Non-emergency feature deployments to core billing, authentication, and data-ingestion services are frozen every Friday after 14:00 UTC until Monday 06:00 UTC. Only SEV-1 hotfixes signed by two Staff Engineers may bypass the freeze.",
            "Automated Rollback Thresholds: Argo Rollouts aborts and reverts any release within 90 seconds if HTTP 5xx rate exceeds 1.5 percent, p99 latency increases by more than 35 percent over baseline, or memory RSS crosses 88 percent of container limit.",
        ],
        "duplicate_stamp": True,
    },
    {
        "page": 7,
        "section": "7. Observability, Log Retention & Telemetry Budgets",
        "paragraphs": [
            "Structured JSON logs are shipped via Fluent Bit to ClickHouse hot storage for 30 days and archived to encrypted S3 Glacier cold storage for 365 days to satisfy SOC 2 Type II compliance.",
            "Distributed traces use OpenTelemetry with 10 percent head-based sampling on healthy requests and 100 percent tail-based sampling on any request containing an HTTP 5xx status, ERR- prefix code, or duration above 2,000 ms.",
            "PII Scrubbing Rule: Credit card PANs, social security numbers, bearer authorization headers, and raw email addresses must be masked at the collector edge before ingestion. Unmasked PII discovered in logs triggers a SEV-2 security incident.",
        ],
        "duplicate_stamp": False,
    },
    {
        "page": 8,
        "section": "8. Post-Incident Review (PIR) & Blameless Culture",
        "paragraphs": [
            "Every SEV-1 and SEV-2 incident requires a written Post-Incident Review (PIR) published within 48 business hours of resolution. The PIR must document a minute-by-minute timeline, root contributing factors, detection gaps, and corrective action items.",
            "Action items labeled P0-FIX must be assigned a single engineering owner and due date within 14 calendar days. Unresolved P0-FIX items block new product launches for the owning service team.",
            "AetherCloud practices strict blameless postmortems: reviews focus on systemic safeguards, automated guardrails, and tooling resilience rather than attributing fault to individual responders.",
        ],
        "duplicate_stamp": False,
    },
    {
        "page": 9,
        "section": "9. Kubernetes Workload Hardening & Resource Quotas (K8S-SEC-14)",
        "paragraphs": [
            "Standard K8S-SEC-14 requires every production container to run as a non-root UID above 10000 with a read-only root filesystem ('readOnlyRootFilesystem: true') and all Linux capabilities dropped.",
            "Admission Controller Policy Kyverno-09 automatically rejects deployments missing CPU requests, memory limits, or an approved image digest from the signed internal registry 'registry.aethercloud.internal'.",
            "GPU and high-memory namespaces must declare PodDisruptionBudgets with 'minAvailable: 2' before autoscaling clusters beyond 20 nodes.",
        ],
        "duplicate_stamp": True,
    },
    {
        "page": 10,
        "section": "10. Customer Data Export & Compliance Audit Requests (GDPR-48H)",
        "paragraphs": [
            "Under policy GDPR-48H, verified customer data deletion or portability requests must be acknowledged within 24 hours and fulfilled across primary databases and ClickHouse partitions within 48 hours.",
            "Engineers executing tenant purge workflows must run 'acli compliance purge-tenant --tenant-id <ID> --ticket <JIRA>' and archive the signed cryptographic deletion receipt in the Compliance Vault for 7 years.",
            "External auditor read-only tokens expire automatically after 72 hours and require Security Officer dual-approval before renewal.",
        ],
        "duplicate_stamp": False,
    },
]


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def render_page_image(page_info: Dict, total_pages: int) -> Image.Image:
    width, height = 1654, 2339  # ~200 DPI A4
    rng = random.Random(42 + page_info["page"])

    # Slight warm off-white scanned paper background
    img = Image.new("RGB", (width, height), (250, 249, 245))
    draw = ImageDraw.Draw(img)

    # Subtle scan border frame
    draw.rectangle([48, 48, width - 48, height - 48], outline=(215, 212, 205), width=2)

    title_font = ImageFont.truetype(FONT_BOLD, 40)
    section_font = ImageFont.truetype(FONT_BOLD, 34)
    body_font = ImageFont.truetype(FONT_REGULAR, 28)
    hf_font = ImageFont.truetype(FONT_REGULAR, 22)
    stamp_font = ImageFont.truetype(FONT_BOLD, 24)

    margin_x = 120
    max_text_width = width - 2 * margin_x

    # Repeating Header
    header_text = "AETHERCLOUD OPERATIONS & INCIDENT HANDBOOK  |  INTERNAL v2.4"
    draw.text((margin_x, 82), header_text, fill=(95, 100, 110), font=hf_font)
    draw.line([(margin_x, 120), (width - margin_x, 120)], fill=(180, 185, 195), width=2)

    y = 165
    if page_info["page"] == 1:
        draw.text((margin_x, y), "AetherCloud Engineering Reliability Manual", fill=(18, 24, 38), font=title_font)
        y += 62
        draw.text((margin_x, y), "Standard Operating Procedures for Production Operations & Incident Response", fill=(70, 80, 95), font=body_font)
        y += 70

    # Section heading
    draw.text((margin_x, y), page_info["section"], fill=(20, 40, 85), font=section_font)
    y += 60

    # Duplicate stamp (to verify Step 2 Duplicate Text removal)
    if page_info.get("duplicate_stamp"):
        stamp = "VERIFIED COPY - INTERNAL ENGINEERING USE ONLY"
        draw.text((margin_x, y), stamp, fill=(135, 55, 55), font=stamp_font)
        y += 34
        draw.text((margin_x, y), stamp, fill=(135, 55, 55), font=stamp_font)
        y += 52

    # Body paragraphs
    for para in page_info["paragraphs"]:
        lines = _wrap_text(draw, para, body_font, max_text_width)
        for line in lines:
            draw.text((margin_x, y), line, fill=(25, 28, 34), font=body_font)
            y += 42
        y += 28

    # Subtle scan specks (very light, keeps OCR crisp while visibly a scanned image)
    for _ in range(180):
        sx = rng.randint(55, width - 55)
        sy = rng.randint(55, height - 55)
        shade = rng.randint(195, 225)
        draw.point((sx, sy), fill=(shade, shade, shade))

    # Repeating Footer + Page Number
    draw.line([(margin_x, height - 145), (width - margin_x, height - 145)], fill=(180, 185, 195), width=2)
    footer_left = "Confidential - AetherCloud Site Reliability & Security"
    footer_right = f"Page {page_info['page']} of {total_pages}"
    draw.text((margin_x, height - 122), footer_left, fill=(95, 100, 110), font=hf_font)
    bbox = draw.textbbox((0, 0), footer_right, font=hf_font)
    draw.text((width - margin_x - (bbox[2] - bbox[0]), height - 122), footer_right, fill=(95, 100, 110), font=hf_font)

    return img


def generate() -> None:
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    total_pages = len(PAGES_CONTENT)
    pdf_doc = pymupdf.open()

    for page_info in PAGES_CONTENT:
        img = render_page_image(page_info, total_pages)
        img_path = PAGES_DIR / f"page_{page_info['page']:02d}.png"
        img.save(img_path, format="PNG")

        # Embed pure raster image into PDF page (zero embedded text layer!)
        page_rect = pymupdf.Rect(0, 0, 595, 842)  # A4 in points
        pdf_page = pdf_doc.new_page(width=page_rect.width, height=page_rect.height)
        pdf_page.insert_image(page_rect, filename=str(img_path))

    pdf_doc.save(PDF_PATH)
    pdf_doc.close()
    print(f"Generated {total_pages} page images in {PAGES_DIR} and scanned PDF at {PDF_PATH}")


if __name__ == "__main__":
    generate()
