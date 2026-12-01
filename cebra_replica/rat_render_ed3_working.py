"""Render the Ext3 working draft while the Soft Time comparison is pending."""
import json
from pathlib import Path

import joblib
import numpy as np

import rat_render_extended_data_3_4_20261028 as ed3


PARENT = ed3.RESULTS / 'figura_1/fig1d_ext3/figure_ext3'
HISTORY = PARENT / 'versione_2026-10-28'
OUTPUT = PARENT / 'bozza_corrente'


def main():
    campaign_path = ed3.embeddings.SOFT / 'CAMPAIGN_STATE.json'
    campaign = json.loads(campaign_path.read_text(encoding='utf-8'))
    specs = tuple(spec for spec in ed3.embeddings.SOFT_SPECS if spec[2][0] != 'time_only')
    inventory = {}
    for letter, rat in ed3.RATS:
        name = rat.capitalize()
        source = ed3.ROOT / 'data/rat_hippocampus' / f'{rat}.jl'
        recorded = HISTORY / letter / name / 'PROVENANCE.json'
        original = json.loads(recorded.read_text(encoding='utf-8'))
        raw = np.asarray(joblib.load(source)['position'], dtype=np.float32)
        panels, records = ed3.figure1.load_panels(rat, raw, ed3.sha(source), specs, campaign)
        if any(record['status'] != 'verified' for record in records):
            raise ValueError(f'Missing or invalid confirmed panel: {name}')
        source_hashes = {record['embedding']: record['embedding_sha256']
                         for record in original['groups']['Soft']['models']}
        if any(source_hashes[record['embedding']] != record['embedding_sha256'] for record in records):
            raise ValueError(f'Historical embedding hash mismatch: {name}')
        for record in records:
            record.update(plotted_dimensions=2, coordinates=[1, 2])
        destination = OUTPUT / 'plot' / letter / name / f'ED3_{rat.upper()}_SOFT'
        plots = ed3.render_ed3(rat, panels, destination, columns=2)
        inventory[name] = dict(
            historical_provenance=ed3.rel(recorded), paper_outputs=original['groups']['Paper']['outputs'],
            soft_panels=records, outputs={ed3.rel(p): ed3.sha(p) for p in plots})
    ed3.write_json(OUTPUT / 'PROVENANCE.json', dict(figure='Extended Data 3',
        status='pending selection of Soft Time version after Achilles sampling experiment',
        training_performed=False, excluded_conditions=['time_only/cnn', 'time_only/transformer'],
        code={ed3.rel(path):ed3.sha(path) for path in (Path(__file__), Path(ed3.__file__))},
        rats=inventory))


if __name__ == '__main__':
    main()
