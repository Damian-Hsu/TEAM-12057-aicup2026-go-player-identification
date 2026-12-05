"""Select the source-only, colour-balanced quality reference and query games."""
import pandas as pd


def select(rows):
    """Select from the source rows with verified replay and feature availability."""
    fields = ['player_id','key','sgf_sha256','color','player_order','game_order']
    rows = rows.loc[:, fields].sort_values(['player_order','game_order'])
    players = rows[['player_id','player_order']].drop_duplicates()
    if (len(players) != 250 or not players.player_id.is_unique or not players.player_order.is_unique
            or not rows.key.is_unique):
        raise ValueError('Source quality requires the original 250 eligible players and unique games')
    layouts = []
    for black in (3, 2):
        selected = []
        used = set()
        for _, group in rows.groupby('player_id', sort=False):
            available = group.loc[~group.sgf_sha256.isin(used)].drop_duplicates('sgf_sha256')
            sides = [available.loc[available.color.eq(color)].head(5+n) for color,n in (('B',black),('W',5-black))]
            if [len(side) for side in sides] != [5+black, 10-black]:
                raise ValueError('Insufficient colour-balanced globally unique source games')
            for side in sides:
                selected.append(side.assign(role=['reference']*5+['query']*(len(side)-5)))
                used.update(side.sgf_sha256)
        layouts.append(pd.concat(selected))
    panel = []
    for i, player in enumerate(players.player_id):
        layout = layouts[i%2]
        group = layout.loc[layout.player_id.eq(player)].sort_values('game_order')
        refs = group.loc[group.role.eq('reference')].assign(slot=range(10))
        query = group.loc[group.role.eq('query')].copy()
        query['slot'] = 2*query.groupby('color').cumcount() + query.color.ne('BW'[i%2]).astype(int)
        panel.extend((refs, query.sort_values('slot')))
    result = pd.concat(panel, ignore_index=True)
    if not result.key.is_unique or not result.sgf_sha256.is_unique:
        raise ValueError('Source quality roles must use distinct SGFs')
    return result[['player_id','key','sgf_sha256','color','role','game_order','slot']]
