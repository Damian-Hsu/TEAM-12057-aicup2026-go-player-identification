"""Identity of the original updated-pool HumanSL game aggregates."""
import hashlib
import json


NAME = 'historical_human_official_game_aggregates'
SOURCE_PINS = {
    'pub2': (
        '88f5c19a412ac5386826cde26a161053cae8991e507ad6e13993e7e10e6446af',
        '1e30e2756613a31035f0d01de8a4609da53baa23340963a88dc8701fb03362cf',
    ),
    'priv2': (
        '01850f739e1709134b54f6a2ff18e9983617c4d59e427f1d1b3c09ee749b2a14',
        '957642757d90f95603cb14a6295725e570eed331481ff1c3ef28103429d2453d',
    ),
}
CONFIG_SHA256 = hashlib.sha256(json.dumps(SOURCE_PINS,sort_keys=True).encode()).hexdigest()
