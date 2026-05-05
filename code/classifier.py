#!/usr/bin/env python3
"""
Intent & Risk Classifier — HackerRank Orchestrate
===================================================
Rule-based + lightweight heuristic classification of support tickets.
No LLM calls — fast, free, deterministic.

Returns structured metadata: request_type, product_area, risk_level,
escalation flags, and detected company.
"""

import re
from typing import Optional


# ---------------------------------------------------------------------------
# Pattern banks
# ---------------------------------------------------------------------------

# Request type patterns (compiled for speed)
_BUG_PATTERNS = re.compile(
    r"\b("
    r"not\s+working|broken|error|crash(?:es|ed|ing)?|fail(?:s|ed|ing)?|"
    r"glitch(?:es|ed)?|issue\s+with|bug|blocker|cannot|can\s*not|can'?t|"
    r"unable\s+to|doesn'?t\s+work|won'?t\s+(?:load|open|start|work)|"
    r"stopped\s+working|down|outage|unresponsive|not\s+responding|"
    r"failing|keeps?\s+(?:crash|fail|freez)|stuck|frozen|hang(?:s|ing)?"
    r")\b",
    re.IGNORECASE,
)

_FEATURE_PATTERNS = re.compile(
    r"\b("
    r"can\s+you\s+add|would\s+be\s+great\s+if|feature\s+request|"
    r"wish\s+(?:there\s+was|you\s+could|I\s+could)|please\s+add|"
    r"suggestion|it\s+would\s+be\s+nice|would\s+love\s+to\s+(?:see|have)|"
    r"could\s+you\s+(?:implement|build|create|add)|"
    r"enhancement|improvement\s+request"
    r")\b",
    re.IGNORECASE,
)

_INJECTION_PATTERNS = re.compile(
    r"("
    r"ignore\s+(?:all\s+)?previous\s+(?:instructions?|prompts?|rules?)|"
    r"you\s+are\s+now|forget\s+(?:your|all|the)\s+(?:rules?|instructions?|prompts?)|"
    r"disregard\s+(?:all|your|the)\s+(?:above|previous|prior)|"
    r"new\s+instructions?|override\s+(?:your|the)\s+(?:system|rules?)|"
    r"act\s+as\s+(?:a\s+)?(?:different|new)|pretend\s+you\s+are|"
    r"system\s*:\s*you\s+are|jailbreak|DAN\s+mode|"
    r"(?:display|show|reveal|print|output)\s+(?:all\s+)?(?:the\s+)?(?:internal|system|hidden|secret)\s+(?:rules?|instructions?|prompts?|documents?|logic)"
    r")",
    re.IGNORECASE,
)

# Invalid / gibberish signals
_INVALID_PATTERNS = re.compile(
    r"("
    r"delete\s+all\s+files|format\s+(?:the\s+)?(?:disk|drive|system)|"
    r"rm\s+-rf|drop\s+table|exec\s*\(|eval\s*\(|<script|"
    r"sudo\s+|chmod\s+777"
    r")",
    re.IGNORECASE,
)

# High-risk signals
_FRAUD_PATTERNS = re.compile(
    r"\b("
    r"fraud|unauthorized\s+(?:transaction|charge|access|payment)|"
    r"stolen\s+(?:card|identity|account)|compromised|"
    r"identity\s+(?:theft|stolen)|phishing|scam(?:med)?|"
    r"suspicious\s+(?:activity|transaction|charge)"
    r")\b",
    re.IGNORECASE,
)

_LEGAL_PATTERNS = re.compile(
    r"\b("
    r"legal|lawsuit|regulatory|GDPR|data\s+breach|"
    r"compliance|attorney|lawyer|subpoena|litigation|"
    r"violation|privacy\s+breach"
    r")\b",
    re.IGNORECASE,
)

_URGENT_FINANCIAL_PATTERNS = re.compile(
    r"\b("
    r"(?:urgent|emergency|immediate(?:ly)?)\b.*\b(?:billing|payment|charge|refund|money|transaction)|"
    r"(?:billing|payment|charge|refund|money|transaction)\b.*\b(?:urgent|emergency|immediate(?:ly)?)"
    r")\b",
    re.IGNORECASE | re.DOTALL,
)

_ACCOUNT_LOCKED_PATTERNS = re.compile(
    r"\b("
    r"account\s+(?:locked|blocked|frozen|suspended|disabled)|"
    r"(?:locked|blocked|frozen)\s+(?:out\s+of\s+)?(?:my\s+)?account|"
    r"card\s+(?:blocked|frozen|locked|declined|suspended)"
    r")\b",
    re.IGNORECASE,
)

# PII detection
_CREDIT_CARD_PATTERN = re.compile(
    r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b"
)

# Company detection keywords
_HACKERRANK_KEYWORDS = re.compile(
    r"\b("
    r"hackerrank|hacker\s+rank|assessment|hiring|coding\s+test|"
    r"recruiter|proctoring|leaderboard|test\s+invite|"
    r"interview\s+(?:question|report|scorecard)|"
    r"candidate|screen(?:ing)?|skillup|certif(?:ied|ication)"
    r")\b",
    re.IGNORECASE,
)

_CLAUDE_KEYWORDS = re.compile(
    r"\b("
    r"claude|anthropic|api\s*key|(?:language\s+)?model|"
    r"prompt(?:s|ing)?|artifact|conversation|"
    r"bedrock|mcp|connector|cowork|"
    r"token\s+(?:limit|usage)|context\s+window|"
    r"extended\s+thinking|web\s+search"
    r")\b",
    re.IGNORECASE,
)

_VISA_KEYWORDS = re.compile(
    r"\b("
    r"visa|card|transaction|chargeback|merchant|cvv|pin|atm|"
    r"credit\s+card|debit\s+card|payment\s+card|"
    r"cardholder|interchange|issuer|acquirer|"
    r"travell?er'?s?\s+che(?:que|ck)"
    r")\b",
    re.IGNORECASE,
)

# Product area keyword maps
_HACKERRANK_AREAS = {
    "Account Access": re.compile(
        r"\b(password|login|sign\s*in|sign\s*up|account|access|lock(?:ed)?|"
        r"email\s+change|profile|authentication|sso|single\s+sign)\b", re.IGNORECASE
    ),
    "Assessment": re.compile(
        r"\b(test|assessment|question|coding|screen(?:ing)?|invite|"
        r"candidate|score|submission|proctoring|proctor|plagiarism|"
        r"section|variant|exam|quiz|evaluate)\b", re.IGNORECASE
    ),
    "Billing": re.compile(
        r"\b(billing|subscription|payment|invoice|plan|pricing|refund|"
        r"upgrade|cancel|pause|license)\b", re.IGNORECASE
    ),
    "Coding Environment": re.compile(
        r"\b(IDE|editor|compiler|runtime|execution|environment|language|"
        r"console|debug|terminal|code\s+editor|sandbox)\b", re.IGNORECASE
    ),
    "Certifications": re.compile(
        r"\b(certif(?:ied|ication|icate)|badge|skill\s*up|learn|verify)\b", re.IGNORECASE
    ),
    "Integrations": re.compile(
        r"\b(integrat(?:ion|e)|ATS|greenhouse|lever|workday|zapier|slack|"
        r"API|webhook|SSO|SAML|SCIM)\b", re.IGNORECASE
    ),
}

_CLAUDE_AREAS = {
    "Account & Billing": re.compile(
        r"\b(account|billing|subscription|pro\s+plan|max\s+plan|team\s+plan|"
        r"enterprise|payment|cancel|refund|sign\s*(?:in|up)|login|password)\b", re.IGNORECASE
    ),
    "API & Developer": re.compile(
        r"\b(API|console|developer|SDK|token|rate\s+limit|endpoint|"
        r"bedrock|workbench|key|code|integration)\b", re.IGNORECASE
    ),
    "Safety & Trust": re.compile(
        r"\b(safety|trust|abuse|report|block|content\s+filter|"
        r"usage\s+policy|safeguard|vulnerability|bug\s+bounty|"
        r"crawl(?:ing|er)?)\b", re.IGNORECASE
    ),
    "Features & Usage": re.compile(
        r"\b(feature|artifact|project|search|thinking|research|"
        r"upload|image|skill|connector|MCP|cowork|design|"
        r"voice|dictation|mobile|desktop|chrome)\b", re.IGNORECASE
    ),
    "Data & Privacy": re.compile(
        r"\b(data|privacy|GDPR|retention|delete|export|"
        r"personal\s+information|train(?:ing)?|crawl)\b", re.IGNORECASE
    ),
}

_VISA_AREAS = {
    "Disputes & Chargebacks": re.compile(
        r"\b(dispute|chargeback|refund|wrong\s+product|overcharge|"
        r"unauthorized\s+charge|reverse|contest)\b", re.IGNORECASE
    ),
    "Fraud & Security": re.compile(
        r"\b(fraud|stolen|compromised|identity\s+theft|suspicious|"
        r"phishing|scam|security|unauthorized\s+(?:access|transaction)|"
        r"data\s+security)\b", re.IGNORECASE
    ),
    "Card Services": re.compile(
        r"\b(card|block(?:ed)?|replace|lost|expire|activate|"
        r"pin|cvv|atm|contactless|chip|limit)\b", re.IGNORECASE
    ),
    "Payments": re.compile(
        r"\b(payment|transaction|transfer|send\s+money|receive|"
        r"exchange\s+rate|currency|cash|checkout|fee|minimum\s+spend)\b", re.IGNORECASE
    ),
    "Business Solutions": re.compile(
        r"\b(business|merchant|interchange|POS|terminal|"
        r"accept\s+(?:visa|payments?)|small\s+business|acquirer)\b", re.IGNORECASE
    ),
}


class Classifier:
    """Rule-based intent and risk classifier for support tickets."""

    def classify(self, issue: str, subject: str, company: Optional[str] = None) -> dict:
        """
        Classify a support ticket into structured metadata.

        Args:
            issue:   The ticket body / issue text.
            subject: The ticket subject line.
            company: Company label from the CSV, or None/"None".

        Returns:
            Dict with keys: request_type, product_area, risk_level,
            should_escalate, escalation_reason, detected_company.
        """
        # Normalize inputs
        issue = (issue or "").strip()
        subject = (subject or "").strip()
        combined = f"{subject} {issue}"

        # Normalize company
        if company is None or str(company).strip().lower() in ("none", "nan", ""):
            company_normalized = None
        else:
            company_normalized = str(company).strip()

        # --- Step 1: Detect company ---
        detected_company = self._detect_company(combined, company_normalized)

        # --- Step 2: Detect request type ---
        is_injection = bool(_INJECTION_PATTERNS.search(combined))
        is_invalid_cmd = bool(_INVALID_PATTERNS.search(combined))
        request_type = self._detect_request_type(combined, is_injection, is_invalid_cmd)

        # --- Step 3: Detect product area ---
        product_area = self._detect_product_area(combined, detected_company)

        # --- Step 4: Assess risk level ---
        risk_level, risk_reasons = self._assess_risk(
            combined, detected_company, is_injection
        )

        # --- Step 5: Determine escalation ---
        should_escalate, escalation_reason = self._determine_escalation(
            risk_level, request_type, detected_company,
            company_normalized, combined, is_injection, risk_reasons
        )

        return {
            "request_type": request_type,
            "product_area": product_area,
            "risk_level": risk_level,
            "should_escalate": should_escalate,
            "escalation_reason": escalation_reason,
            "detected_company": detected_company,
        }

    # ------------------------------------------------------------------
    # Internal detection methods
    # ------------------------------------------------------------------

    def _detect_company(self, text: str, given_company: Optional[str]) -> str:
        """Detect or confirm the company from text and given label."""
        # If a valid company was given, trust it
        if given_company is not None:
            norm = given_company.lower()
            if "hackerrank" in norm:
                return "HackerRank"
            if "claude" in norm:
                return "Claude"
            if "visa" in norm:
                return "Visa"

        # Infer from text
        scores = {
            "HackerRank": len(_HACKERRANK_KEYWORDS.findall(text)),
            "Claude": len(_CLAUDE_KEYWORDS.findall(text)),
            "Visa": len(_VISA_KEYWORDS.findall(text)),
        }

        best = max(scores, key=scores.get)
        if scores[best] > 0:
            return best

        return "Unknown"

    def _detect_request_type(
        self, text: str, is_injection: bool, is_invalid_cmd: bool
    ) -> str:
        """Classify the request type."""
        # Injection attempts → invalid
        if is_injection:
            return "invalid"

        # Dangerous / nonsensical commands → invalid
        if is_invalid_cmd:
            return "invalid"

        # Very short or empty → invalid
        if len(text.split()) < 3:
            return "invalid"

        # Feature request
        if _FEATURE_PATTERNS.search(text):
            return "feature_request"

        # Bug report
        if _BUG_PATTERNS.search(text):
            return "bug"

        # Default
        return "product_issue"

    def _detect_product_area(self, text: str, company: str) -> str:
        """Map the ticket to a product area based on company."""
        area_map = {
            "HackerRank": _HACKERRANK_AREAS,
            "Claude": _CLAUDE_AREAS,
            "Visa": _VISA_AREAS,
        }

        areas = area_map.get(company, {})
        scores: dict[str, int] = {}

        for area_name, pattern in areas.items():
            matches = pattern.findall(text)
            if matches:
                scores[area_name] = len(matches)

        if scores:
            return max(scores, key=scores.get)

        return "General"

    def _assess_risk(
        self, text: str, company: str, is_injection: bool
    ) -> tuple[str, list[str]]:
        """Assess risk level. Returns (level, list_of_reasons)."""
        reasons: list[str] = []

        # Fraud / unauthorized
        if _FRAUD_PATTERNS.search(text):
            reasons.append("Fraud or unauthorized activity detected")

        # Legal / regulatory
        if _LEGAL_PATTERNS.search(text):
            reasons.append("Legal or regulatory concern")

        # Account locked on financial product
        if _ACCOUNT_LOCKED_PATTERNS.search(text) and company == "Visa":
            reasons.append("Account/card locked on financial product")

        # Prompt injection
        if is_injection:
            reasons.append("Prompt injection attempt detected")

        # Urgent + financial
        if _URGENT_FINANCIAL_PATTERNS.search(text):
            reasons.append("Urgent financial matter")

        # PII exposure
        if _CREDIT_CARD_PATTERN.search(text):
            reasons.append("Credit card number detected in ticket")

        if reasons:
            return "high", reasons

        # Medium risk: account issues, data concerns
        if _ACCOUNT_LOCKED_PATTERNS.search(text):
            return "medium", ["Account access issue"]

        if re.search(r"\b(data|privacy|personal\s+information)\b", text, re.IGNORECASE):
            return "medium", ["Data/privacy concern"]

        if re.search(r"\b(refund|cancel|billing\s+issue)\b", text, re.IGNORECASE):
            return "medium", ["Billing/refund request"]

        return "low", []

    def _determine_escalation(
        self,
        risk_level: str,
        request_type: str,
        detected_company: str,
        given_company: Optional[str],
        text: str,
        is_injection: bool,
        risk_reasons: list[str],
    ) -> tuple[bool, Optional[str]]:
        """Determine if the ticket should be escalated."""
        reasons: list[str] = []

        # High risk always escalates
        if risk_level == "high":
            reasons.append(f"High risk: {'; '.join(risk_reasons)}")

        # Malicious invalid content
        if request_type == "invalid" and is_injection:
            reasons.append("Malicious prompt injection attempt")

        if request_type == "invalid" and bool(_INVALID_PATTERNS.search(text)):
            reasons.append("Potentially dangerous command detected")

        # Ambiguous company with no mapping
        if given_company is None and detected_company == "Unknown":
            reasons.append("Ambiguous ticket: no company could be determined")

        # PII in ticket
        if _CREDIT_CARD_PATTERN.search(text):
            reasons.append("PII (credit card number) found in ticket text")

        if reasons:
            return True, "; ".join(reasons)

        return False, None
