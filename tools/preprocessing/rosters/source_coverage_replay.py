"""Validate source coverage queries and strict normal-phase targets on CPU."""
from dataclasses import dataclass
import hashlib

from .additional_selection import classification
from .coverage_evidence import turn_bits, turns_from_bits
from .sgf_contract import SourceGame


@dataclass(frozen=True)
class SnapshotCoverage:
    status: str
    extracted: int | None
    target: int | None
    valid: bool
    raw_sha256: str
    color: str


def checked_queries(game, queries):
    extracted = 0
    for content_id, expected_digest, mask in queries:
        if game.query('n2_'+content_id, turns_from_bits(mask)).digest() != expected_digest:
            raise ValueError('Cached source query digest differs from the raw SGF')
        extracted |= mask
    return extracted


def snapshot_coverage(sgf, color, queries, replay):
    raw_sha = hashlib.sha256(sgf.encode()).hexdigest()
    if not queries:
        return SnapshotCoverage('confirmed_not_extracted', None, None, True, raw_sha, color)
    extracted, target, valid = 0, None, True
    try:
        game = SourceGame.build(sgf, color, color_semantics='actual')
        extracted = checked_queries(game, queries)
        if replay is not None and replay[0] == game.raw_sha256:
            target = replay[1]
    except (ValueError, TypeError, IndexError):
        valid = False
    return SnapshotCoverage(classification(extracted, target, valid), extracted, target, valid, raw_sha, color)


def normal_phase_targets(game, sgf, encoder):
    black, white = len(game.setup), 0
    eligible, passes, normal_moves = [], 0, 0
    board = encoder.board_type
    for turn, color, move, state, _ in encoder._positions(sgf):
        pla = board.BLACK if color == 'B' else board.WHITE
        if (state.board.pla != pla or state.board.num_non_pass_moves_made[board.BLACK] != black
                or state.board.num_non_pass_moves_made[board.WHITE] != white
                or len(state.moves) != turn or len(state.boards) != turn+1):
            raise ValueError('Source replay counters, history or player-to-move differ')
        normal_moves = turn+1
        if color == game.target_color:
            eligible.append(turn)
            passes += int(move == 361)
        if move != 361:
            if color == 'B':
                black += 1
            else:
                white += 1
    if not eligible:
        raise ValueError('Empty legal source target set')
    return eligible, passes, len(game.moves)-normal_moves


def replay_candidate(key, sgf, snapshot, queries, encoder, validation_hashes):
    game = SourceGame.build(sgf, key[3], color_semantics='actual')
    if game.raw_sha256 != snapshot.raw_sha256 or key[3] != snapshot.color:
        raise ValueError('Source snapshot belongs to another raw SGF or color')
    if game.raw_sha256 in validation_hashes:
        raise ValueError('Exact source SGF intersects validation players')
    if checked_queries(game, queries) != (snapshot.extracted or 0):
        raise ValueError('Source snapshot extracted turns differ from its committed queries')
    eligible, passes, excluded = normal_phase_targets(game, sgf, encoder)
    target = turn_bits(eligible)
    if snapshot.target is not None and snapshot.target != target:
        raise ValueError('Fresh source replay differs from bound historical replay')
    extracted = snapshot.extracted or 0
    present = extracted & target
    missing = target & ~present
    return dict(key=key, raw_sha256=game.raw_sha256, prior_status=snapshot.status,
        eligible_turns=eligible, existing_turns=list(turns_from_bits(present)),
        missing_turns=list(turns_from_bits(missing)), pass_target_moves=passes,
        excluded_moves=excluded, cache_outside_normal_turns=(extracted & ~target).bit_count())
