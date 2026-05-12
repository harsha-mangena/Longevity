from __future__ import annotations

import os

import pytest

from longevity.task_d import EvidenceClient


def _assert_success(result) -> None:
    assert result.status == "success"
    assert isinstance(result.data, list)


def test_pubmed_search_vcr(vcr_instance) -> None:
    client = EvidenceClient()
    with vcr_instance.use_cassette("pubmed_search.yaml"):
        result = client.pubmed_search("aging")
    _assert_success(result)


def test_pubmed_fetch_vcr(vcr_instance) -> None:
    client = EvidenceClient()
    with vcr_instance.use_cassette("pubmed_fetch.yaml"):
        result = client.pubmed_fetch("31452104")
    _assert_success(result)


def test_clinical_trials_search_vcr(vcr_instance) -> None:
    client = EvidenceClient()
    with vcr_instance.use_cassette("clinical_trials_search.yaml"):
        result = client.clinical_trials_search("diabetes")
    _assert_success(result)


def test_clinical_trials_fetch_vcr(vcr_instance) -> None:
    client = EvidenceClient()
    with vcr_instance.use_cassette("clinical_trials_fetch.yaml"):
        result = client.clinical_trials_fetch("NCT00001372")
    _assert_success(result)


def test_faers_search_vcr(vcr_instance) -> None:
    client = EvidenceClient()
    with vcr_instance.use_cassette("faers_search.yaml"):
        result = client.faers_search("patient.drug.medicinalproduct:aspirin")
    _assert_success(result)


def test_faers_fetch_vcr(vcr_instance) -> None:
    client = EvidenceClient()
    with vcr_instance.use_cassette("faers_fetch.yaml"):
        result = client.faers_fetch("10003395")
    _assert_success(result)


def test_nhanes_search_vcr(vcr_instance) -> None:
    client = EvidenceClient()
    with vcr_instance.use_cassette("nhanes_search.yaml"):
        result = client.nhanes_search("demographics")
    _assert_success(result)


def test_nhanes_fetch_vcr(vcr_instance) -> None:
    client = EvidenceClient()
    with vcr_instance.use_cassette("nhanes_fetch.yaml"):
        result = client.nhanes_fetch("row-nreh_3kih_az5z")
    _assert_success(result)


def test_string_search_vcr(vcr_instance) -> None:
    client = EvidenceClient()
    with vcr_instance.use_cassette("string_search.yaml"):
        result = client.string_search("TP53")
    _assert_success(result)


def test_string_fetch_vcr(vcr_instance) -> None:
    client = EvidenceClient()
    with vcr_instance.use_cassette("string_fetch.yaml"):
        result = client.string_fetch("TP53")
    _assert_success(result)


@pytest.mark.skipif(os.getenv("LIVE_API_TESTS") != "1", reason="Live API tests disabled")
@pytest.mark.parametrize(
    "call",
    [
        lambda client: client.pubmed_search("aging"),
        lambda client: client.clinical_trials_search("diabetes"),
        lambda client: client.faers_search("patient.drug.medicinalproduct:aspirin"),
        lambda client: client.nhanes_search("demographics"),
        lambda client: client.string_search("TP53"),
    ],
)
def test_live_calls(call) -> None:
    client = EvidenceClient()
    result = call(client)
    _assert_success(result)
