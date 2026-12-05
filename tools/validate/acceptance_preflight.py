"""Inspect four-pool acceptance prerequisites without fitting or reading feature values."""
import json
from pathlib import Path

from .. import PROJECT_ROOT
from ..features.human_official_aggregates import NAME as HUMAN_AGGREGATES
from ..features.import_evidence_move_archive import NAME as HUMAN_MOVESET
from ..features.index import file_sha256
from ..features.standard_official_archive import NAME as STANDARD_OFFICIAL_ARCHIVE
from ..features.standard_official_aggregates import NAME as STANDARD_AGGREGATES
from ..preprocessing.official import OFFICIAL_POOLS, TESTING_DIR, read_template
from ..training.asset_registries import RAW_POLICY, FROZEN_POLICY, candidate_records
from ..training.portability import project_path
from .submission import ORIGINAL_SUBMISSION_SHA256

FROZEN_ARCHIVE_RECIPES = {
    "pub": ("historical_teacher_original_official_game_aggregates",),
    "priv": ("historical_teacher_original_official_game_aggregates",),
    "pub2": (STANDARD_OFFICIAL_ARCHIVE, STANDARD_AGGREGATES, "historical_human_centered_3k", "historical_human_raw_9d",
             "historical_human_policy_9d_official", HUMAN_AGGREGATES, HUMAN_MOVESET),
    "priv2": (STANDARD_OFFICIAL_ARCHIVE, STANDARD_AGGREGATES, "historical_human_centered_3k", "historical_human_raw_9d",
              "historical_human_policy_9d_official", HUMAN_AGGREGATES, HUMAN_MOVESET),
}


def verify_original_reference(path):
    digest = file_sha256(Path(path))
    if digest != ORIGINAL_SUBMISSION_SHA256:
        raise ValueError("Reference CSV does not have the original submission SHA-256")
    return digest


def _assets(config, root):
    policy = config.training_data_policy
    catalog = json.loads((root / "models/training/catalog.json").read_bytes())
    if config.rebuilt_assets is None:
        records = candidate_records(policy, root=root)
    else:
        path = Path(config.rebuilt_assets).resolve()
        path.relative_to(root)
        records = json.loads(path.read_bytes())
    required = {row["name"] for row in catalog["assets"]}
    matched, rejected = [], []
    allowed = (RAW_POLICY,) if policy == RAW_POLICY else (RAW_POLICY, FROZEN_POLICY)
    for name in sorted(required & records.keys()):
        try:
            record = records[name]
            proof = project_path(record["receipt"], root=root)
            valid = (file_sha256(proof) == record["receipt_sha256"]
                     and json.loads(proof.read_bytes())["data_origin"] in allowed)
        except (KeyError, TypeError, OSError, ValueError):
            valid = False
        (matched if valid else rejected).append(name)
    return dict(required=len(required), receipts_with_matching_policy=matched,
                missing=sorted(required - records.keys()), rejected_receipts=rejected)


def inspect(config, *, root=PROJECT_ROOT):
    from .features import ORIGINAL_COMPILED, UPDATED_FRESH_RAW, UPDATED_FRESH_POLICY, fresh_coverage
    from ..features.index import FeatureIndex

    root = Path(root).resolve()
    policy = config.training_data_policy
    if policy not in (RAW_POLICY, FROZEN_POLICY):
        raise ValueError("Unknown acceptance data policy")
    data_root, features = Path(config.data_root).resolve(), Path(config.features_dir).resolve()
    files = {pool: all((data_root / TESTING_DIR / name).is_file() for name in names)
             for pool, names in OFFICIAL_POOLS.items()}
    try:
        questions = read_template(data_root)
    except FileNotFoundError:
        questions = []
    path = Path(config.reference_csv).resolve() if config.reference_csv else None
    reference = dict(exists=bool(path and path.is_file()), matches_original=False)
    if reference["exists"]:
        try:
            reference["sha256"] = verify_original_reference(path)
            reference["matches_original"] = True
        except ValueError:
            reference["reason"] = "Reference CSV does not have the original submission SHA-256"
    output = Path(config.output).resolve()
    assets = _assets(config, root)
    coverage, frozen_coverage, membership = {}, {}, {}
    if (features / "index.sqlite").is_file():
        with FeatureIndex(features / "index.sqlite", read_only=True) as index:
            for pool in files:
                membership[pool] = index.db.execute("""
                    SELECT count(*) FROM (
                        SELECT DISTINCT game_id,color FROM memberships WHERE dataset='official' AND pool=?
                    )
                """, (pool,)).fetchone()[0]
        if policy == RAW_POLICY:
            for pool, count in membership.items():
                if count:
                    names = (ORIGINAL_COMPILED,) if pool in ("pub", "priv") else UPDATED_FRESH_RAW + UPDATED_FRESH_POLICY
                    coverage.update(fresh_coverage(features, pools=(pool,), names=names))
        else:
            for pool in (pool for pool, count in membership.items() if count):
                recipes = fresh_coverage(features, pools=(pool,), names=FROZEN_ARCHIVE_RECIPES[pool])
                frozen_coverage.update({key: dict(views=value["views"], missing_views=value["missing_views"])
                                        for key, value in recipes.items()})
    blockers = []
    if not reference["matches_original"]:
        blockers.append("Original submission CSV is missing or its SHA-256 differs")
    if output.exists() or output == path:
        blockers.append("Select a new independent submission output path")
    if not all(files.values()) or len(questions) != 1600 or len(set(questions)) != 1600:
        blockers.append("Four official inputs or the 1,600-question template are incomplete")
    if set(membership) != set(files) or any(
        count != (45000 if pool in ("pub", "priv") else 7100) for pool, count in membership.items()
    ):
        blockers.append("Official memberships are incomplete in the primary index")
    if assets["missing"] or assets["rejected_receipts"]:
        blockers.append("Required independently rebuilt assets are missing or fail the selected receipt policy")
    if policy == RAW_POLICY:
        if any(value["missing_views"] or value["indexed_without_receipt"] for value in coverage.values()):
            blockers.append("Official raw SGF feature coverage is incomplete")
    else:
        if any(value["missing_views"] for value in frozen_coverage.values()):
            blockers.append("Required frozen official archive features are missing")
        blockers.append("Frozen-library inference still needs the original-format scorer")
    return dict(policy=policy, prerequisites_present=not blockers, blockers=blockers,
                reference=reference, official_files_present=files, template_questions=len(questions),
                official_membership_views=membership, raw_recipe_coverage=coverage,
                frozen_archive_coverage=frozen_coverage, assets=assets,
                feature_values_read=False, weights_read=False, primary_index_written=False)
