import asyncio
import logging
import threading
from typing import Any, Dict

import aiohttp
from tenacity import retry, stop_after_attempt, wait_exponential

from core.security import normalize_variant_id
from core.state import DebateState

logger = logging.getLogger(__name__)

MYVARIANT_ENDPOINT = "https://myvariant.info/v1/query"
NCBI_REFSNP_ENDPOINT = "https://api.ncbi.nlm.nih.gov/variation/v0/refsnp"
HTTP_TIMEOUT_SECONDS = 15


def _run_coro_sync(coro):
    """Run an async coroutine from sync contexts, including active-loop environments."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result_holder = {}
    error_holder = {}

    def _worker() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result_holder["value"] = loop.run_until_complete(coro)
        except Exception as exc:  # pragma: no cover - defensive handoff path
            error_holder["error"] = exc
        finally:
            loop.close()

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    worker.join()

    if "error" in error_holder:
        raise error_holder["error"]

    return result_holder.get("value")


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def fetch_myvariant(variant_id: str) -> dict:
    timeout = aiohttp.ClientTimeout(total=HTTP_TIMEOUT_SECONDS)
    headers = {"Accept": "application/json", "User-Agent": "SNPDebate/1.0"}
    params = {"q": f"dbsnp.rsid:{variant_id} OR clinvar.rsid:{variant_id} OR {variant_id}", "fields": "all", "size": 1}

    async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:
        async with session.get(
            MYVARIANT_ENDPOINT,
            params=params,
            allow_redirects=False,
        ) as response:
            response.raise_for_status()
            if response.content_type != "application/json":
                raise ValueError("Unexpected response format from MyVariant.")
            return await response.json()


@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=4))
async def refsnp_exists(variant_id: str) -> bool:
    lowered = variant_id.lower().strip()
    if not lowered.startswith("rs"):
        return False
    rs_number = lowered[2:]
    if not rs_number.isdigit():
        return False

    timeout = aiohttp.ClientTimeout(total=HTTP_TIMEOUT_SECONDS)
    headers = {"Accept": "application/json", "User-Agent": "SNPDebate/1.0"}
    url = f"{NCBI_REFSNP_ENDPOINT}/{rs_number}"

    async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:
        async with session.get(url, allow_redirects=False) as response:
            if response.status == 404:
                return False
            if response.status >= 400:
                response.raise_for_status()
            return True

def distill_variant_data(raw_json: dict) -> dict:
    distilled: Dict[str, Any] = {
        "clinvar_significance": None,
        "clinvar_review_status": None,
        "gnomad_af": None,
        "cadd_phred": None,
        "sift_score": None,
        "polyphen_score": None
    }
    
    # 1. clinvar_significance and review_status
    clinvar = raw_json.get("clinvar", {})
    rcv = clinvar.get("rcv", {}) if isinstance(clinvar, dict) else (clinvar[0].get("rcv", {}) if isinstance(clinvar, list) and clinvar else {})
    if isinstance(rcv, list) and rcv:
        rcv = rcv[0]
        
    if isinstance(rcv, dict):
        distilled["clinvar_significance"] = rcv.get("clinical_significance")
        distilled["clinvar_review_status"] = rcv.get("review_status")
        
    # 2. gnomad_af
    gnomad_exome = raw_json.get("gnomad_exome", {})
    af = gnomad_exome.get("af", {}) if isinstance(gnomad_exome, dict) else {}
    if isinstance(af, dict):
        distilled["gnomad_af"] = af.get("af")
    elif isinstance(af, (float, int)):
        distilled["gnomad_af"] = af
        
    # 3. cadd_phred
    cadd = raw_json.get("cadd", {})
    if isinstance(cadd, dict):
        distilled["cadd_phred"] = cadd.get("phred")
        
    # 4. sift_score and polyphen_score
    snpeff = raw_json.get("snpeff", {})
    ann = snpeff.get("ann", {}) if isinstance(snpeff, dict) else {}
    if isinstance(ann, list) and ann:
        ann = ann[0]
        
    if isinstance(ann, dict):
        sift = ann.get("sift", {})
        if isinstance(sift, dict):
            distilled["sift_score"] = sift.get("score")
            
        polyphen = ann.get("polyphen", {})
        if isinstance(polyphen, dict):
            distilled["polyphen_score"] = polyphen.get("score")
            
    return distilled

def gather_evidence(state: DebateState) -> DebateState:
    variant_id = state.get("variant_id")
    if not variant_id:
        return state

    try:
        normalized_variant_id = normalize_variant_id(variant_id)
    except ValueError:
        state["api_payload"] = {"error": "Variant ID format is invalid."}
        return state

    state["variant_id"] = normalized_variant_id

    try:
        raw_data = _run_coro_sync(fetch_myvariant(normalized_variant_id))
        hits = raw_data.get("hits", [])
        if hits:
            distilled_data = distill_variant_data(hits[0])
            state["api_payload"] = distilled_data
        else:
            try:
                exists = _run_coro_sync(refsnp_exists(normalized_variant_id))
            except Exception:
                exists = False
            if normalized_variant_id.lower().startswith("rs"):
                if exists:
                    state["api_payload"] = {"error": "Variant exists but is not indexed in MyVariant."}
                else:
                    state["api_payload"] = {"error": "Variant not found: RefSNP does not exist."}
            else:
                state["api_payload"] = {"error": "Variant not found"}
    except asyncio.TimeoutError:
        state["api_payload"] = {"error": "MyVariant request timed out."}
    except aiohttp.ClientResponseError as exc:
        logger.warning("MyVariant request failed with status %s", exc.status)
        state["api_payload"] = {"error": f"MyVariant request failed (HTTP {exc.status})."}
    except Exception:
        logger.exception("Unexpected failure while gathering evidence.")
        state["api_payload"] = {"error": "Unexpected error while fetching evidence."}
        
    return state
