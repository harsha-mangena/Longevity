"""Unified Python client library for biomedical evidence sources.

Wraps five external APIs:

- **PubMed** (E-utilities)
- **ClinicalTrials.gov** (v2 API)
- **FDA FAERS** (openFDA)
- **NHANES** (CDC Socrata)
- **STRING-DB**

Every method returns a typed ``SearchResult`` — either a
:class:`Success` or a :class:`Failure`.  Network and HTTP errors never
raise; they are captured as ``Failure`` records.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from .http_client import HttpClient
from .models import SearchResult


class EvidenceClient:
    """Unified client for querying biomedical evidence APIs.

    Parameters:
        timeout_seconds: Per-request timeout (default 30s).
        cache_ttl_seconds: In-memory cache TTL (default 300s).
        max_retries: Maximum retries on 429 responses (default 3).
    """

    def __init__(
        self,
        timeout_seconds: int = 30,
        cache_ttl_seconds: int = 300,
        max_retries: int = 3,
    ) -> None:
        self._http = HttpClient(
            timeout_seconds=timeout_seconds,
            cache_ttl_seconds=cache_ttl_seconds,
            max_retries=max_retries,
        )

    # ---- PubMed (E-utilities) ----

    def pubmed_search(self, term: str, retmax: int = 20) -> SearchResult:
        """Search PubMed for articles matching *term*.

        Endpoint: ``https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi``

        Rate-limit policy: NCBI recommends ≤ 3 requests/second without
        an API key.  With an API key, ≤ 10 requests/second.
        """
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        params = {
            "db": "pubmed",
            "term": term,
            "retmode": "json",
            "retmax": retmax,
        }
        return self._http.get_json(
            source="pubmed",
            url=url,
            params=params,
            query_id=_query_id(),
            transform=_pubmed_search_transform,
        )

    def pubmed_fetch(self, pubmed_id: str) -> SearchResult:
        """Fetch PubMed article summary by ID.

        Endpoint: ``https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi``

        Rate-limit policy: Same as ``pubmed_search``.
        """
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        params = {
            "db": "pubmed",
            "id": pubmed_id,
            "retmode": "json",
        }
        return self._http.get_json(
            source="pubmed",
            url=url,
            params=params,
            query_id=_query_id(),
            transform=_wrap_payload,
        )

    # ---- ClinicalTrials.gov v2 API ----

    def clinical_trials_search(self, term: str, page_size: int = 10) -> SearchResult:
        """Search ClinicalTrials.gov for studies matching *term*.

        Endpoint: ``https://clinicaltrials.gov/api/v2/studies``

        Rate-limit policy: Not explicitly documented.  The client uses
        exponential backoff with ``Retry-After`` honoring on 429.
        """
        url = "https://clinicaltrials.gov/api/v2/studies"
        params = {
            "query.term": term,
            "pageSize": page_size,
        }
        return self._http.get_json(
            source="clinicaltrials",
            url=url,
            params=params,
            query_id=_query_id(),
            transform=lambda payload: payload.get("studies", []) if isinstance(payload, dict) else [],
        )

    def clinical_trials_fetch(self, nct_id: str) -> SearchResult:
        """Fetch a single clinical trial by NCT ID.

        Endpoint: ``https://clinicaltrials.gov/api/v2/studies/{nctId}``

        Rate-limit policy: Same as ``clinical_trials_search``.
        """
        url = f"https://clinicaltrials.gov/api/v2/studies/{nct_id}"
        return self._http.get_json(
            source="clinicaltrials",
            url=url,
            params=None,
            query_id=_query_id(),
            transform=_wrap_payload,
        )

    # ---- FDA FAERS (openFDA) ----

    def faers_search(self, term: str, limit: int = 10) -> SearchResult:
        """Search FDA FAERS for adverse-event reports.

        Endpoint: ``https://api.fda.gov/drug/event.json``

        Rate-limit policy: openFDA allows 240 requests/minute without
        an API key, 120 requests/minute per IP.
        """
        url = "https://api.fda.gov/drug/event.json"
        params = {
            "search": term,
            "limit": limit,
        }
        return self._http.get_json(
            source="faers",
            url=url,
            params=params,
            query_id=_query_id(),
            transform=lambda payload: payload.get("results", []) if isinstance(payload, dict) else [],
        )

    def faers_fetch(self, safety_report_id: str) -> SearchResult:
        """Fetch a single FAERS report by safety report ID.

        Endpoint: ``https://api.fda.gov/drug/event.json``
        (filtered by ``safetyreportid``).

        Rate-limit policy: Same as ``faers_search``.
        """
        url = "https://api.fda.gov/drug/event.json"
        params = {
            "search": f"safetyreportid:{safety_report_id}",
            "limit": 1,
        }
        return self._http.get_json(
            source="faers",
            url=url,
            params=params,
            query_id=_query_id(),
            transform=lambda payload: payload.get("results", []) if isinstance(payload, dict) else [],
        )

    # ---- NHANES (CDC Socrata) ----

    def nhanes_search(self, term: str, limit: int = 10) -> SearchResult:
        """Search NHANES data on the CDC Socrata platform.

        Endpoint: ``https://data.cdc.gov/resource/6rvp-rahv.json``

        Rate-limit policy: CDC Socrata limits vary per dataset.  The
        client uses exponential backoff on 429 with ``Retry-After``.
        """
        url = "https://data.cdc.gov/resource/6rvp-rahv.json"
        params = {
            "$limit": limit,
            "$q": term,
        }
        return self._http.get_json(
            source="nhanes",
            url=url,
            params=params,
            query_id=_query_id(),
            transform=_ensure_list,
        )

    def nhanes_fetch(self, record_id: str) -> SearchResult:
        """Fetch a single NHANES record by row ID.

        Endpoint: ``https://data.cdc.gov/resource/6rvp-rahv.json``
        (filtered by ``:id``).

        Rate-limit policy: Same as ``nhanes_search``.
        """
        url = "https://data.cdc.gov/resource/6rvp-rahv.json"
        params = {
            "$limit": 1,
            "$where": f":id='{record_id}'",
        }
        return self._http.get_json(
            source="nhanes",
            url=url,
            params=params,
            query_id=_query_id(),
            transform=_ensure_list,
        )

    # ---- STRING-DB ----

    def string_search(self, identifier: str, species: int = 9606, limit: int = 10) -> SearchResult:
        """Search STRING-DB for protein interaction partners.

        Endpoint: ``https://string-db.org/api/json/interaction_partners``

        Rate-limit policy: STRING-DB asks users to be courteous; no
        formal rate limit is published.  Backoff on 429.
        """
        url = "https://string-db.org/api/json/interaction_partners"
        params = {
            "identifiers": identifier,
            "species": species,
            "limit": limit,
        }
        return self._http.get_json(
            source="stringdb",
            url=url,
            params=params,
            query_id=_query_id(),
            transform=_ensure_list,
        )

    def string_fetch(self, identifier: str, species: int = 9606) -> SearchResult:
        """Fetch STRING-DB protein interaction network.

        Endpoint: ``https://string-db.org/api/json/network``

        Rate-limit policy: Same as ``string_search``.
        """
        url = "https://string-db.org/api/json/network"
        params = {
            "identifiers": identifier,
            "species": species,
        }
        return self._http.get_json(
            source="stringdb",
            url=url,
            params=params,
            query_id=_query_id(),
            transform=_ensure_list,
        )


def _query_id() -> str:
    return str(uuid4())


def _pubmed_search_transform(payload: Any) -> list[Any]:
    if not isinstance(payload, dict):
        return []
    result = payload.get("esearchresult", {})
    if not isinstance(result, dict):
        return []
    return result.get("idlist", [])


def _wrap_payload(payload: Any) -> list[Any]:
    return [payload]


def _ensure_list(payload: Any) -> list[Any]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return payload
    return [payload]
