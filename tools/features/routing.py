"""Shared placement and pool boundaries for newly generated feature shards."""
from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class Route:
    """Identify one dataset/pool ownership boundary for a new feature or replay shard."""

    dataset: str
    pool: str

    @property
    def category(self):
        """Map dataset aliases to training, validation, or official, rejecting unclassified names."""
        names={'official':'official','training':'training','train':'training',
               'validate':'validation','validation':'validation'}
        if self.dataset not in names:raise ValueError('Unclassified feature dataset: '+self.dataset)
        return names[self.dataset]


def _component(value):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',value):raise ValueError('Unsafe feature route component')
    return value


def partition_views(index,views,*,dataset=None,pool=None,role=None):
    """Group views by their unique selected dataset/pool membership.

    Filters accept strings, iterables or None. Preserve incoming view order within
    each Route, without duplicating game/color IDs across routes. Ambiguous selected
    ownership or one official view shared by multiple official pools raises
    ValueError. Only reads membership metadata; existing shard paths are not moved.
    """
    filters={key:None if value is None else {value} if isinstance(value,str) else set(value)
             for key,value in [('dataset',dataset),('pool',pool),('role',role)]}
    result={}
    for start in range(0,len(views),400):
        batch=views[start:start+400];ids=sorted({v.game_id for v in batch})
        rows=index.db.execute(f"SELECT DISTINCT game_id,color,dataset,pool,role FROM memberships WHERE game_id IN ({','.join('?' for _ in ids)})",ids).fetchall()
        owners={};official={}
        for game,color,data,group,use in rows:
            route=Route(data,group)
            if data=='official':official.setdefault((game,color),set()).add(route)
            if all(filters[k] is None or val in filters[k] for k,val in [('dataset',data),('pool',group),('role',use)]):
                route.category;_component(group);owners.setdefault((game,color),set()).add(route)
        for view in batch:
            routes=owners.get((view.game_id,view.color),set())
            if len(routes)!=1:raise ValueError(f'Ambiguous feature route for {view.game_id}/{view.color}: {sorted(map(str,routes))}')
            route=next(iter(routes))
            if route.dataset=='official' and len(official[(view.game_id,view.color)])!=1:
                raise ValueError('One game/color belongs to multiple official pools; unscoped feature primary key cannot represent separate copies')
            result.setdefault(route,[]).append(view)
    return result


def assert_route(index,views,route):
    """Raise ValueError unless every supplied view belongs to exactly the explicit packet route."""
    if route is None:raise ValueError('Missing explicit packet route')
    actual=partition_views(index,views,dataset=route.dataset,pool=route.pool)
    if list(actual)!=[route] or len(actual[route])!=len(views):raise ValueError('Cross-scope feature packet')


def shard_folder(root,route,*,spec=None,replay=None):
    """Return the contained destination for one feature recipe or one replay recipe.

    Provide exactly one of spec/replay. Features route by network/profile family,
    dataset category, pool, recipe name and precision; replays use their independent
    replay/category/pool/recipe subtree. Unsafe components, unknown categories or
    escaping paths fail. This computes a Path without creating or moving files.
    """
    if (spec is None)==(replay is None):raise ValueError('Need one feature recipe or replay recipe')
    root=Path(root).resolve()
    if replay is not None:
        path=root/'replay'/route.category/_component(route.pool)/_component(replay)
    else:
        family='katago_teacher' if spec.network=='standard' else {'3k':'katago_humansl_3k','9d':'katago_humansl_9d'}[spec.profile]
        path=root/family/route.category/_component(route.pool)/_component(spec.name)/_component(spec.precision)
    path=path.resolve();path.relative_to(root)
    return path
