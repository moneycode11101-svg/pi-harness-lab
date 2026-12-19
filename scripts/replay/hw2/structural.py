"""Development model. Separate the first call from the cost after requesting tools."""
from __future__ import annotations
from dataclasses import replace
from math import log1p
if __package__:
    from . import world as w, phase
else:
    import world as w, phase


class Structural(phase.Phased):
    def forecast(self,q,d,*,ignore_query=False,ignore_design=False):
        result = super().forecast(q,d,ignore_query=ignore_query,ignore_design=ignore_design)
        if ignore_query or d.protocol!="short":
            return result
        rows = [o for o in self.rows if o.design.protocol==d.protocol
                and (o.query.turn==1)==(q.turn==1)]
        # Exclude media examples from text costs and vice versa whenever possible.
        want = phase.demand(q)
        if not want:
            return result
        work = [o for o in rows if phase.demand(o.query)]
        same_medium = [o for o in work if (q.file_bytes is None)==(o.query.file_bytes is None)]
        if not same_medium:
            return result
        # Estimate the returned payload from recorded work, without assuming that a file
        # will be pasted in full. Large searchable files and media can yield tiny excerpts.
        examples = []
        for o in same_medium:
            t = o.query
            cost = (.7*abs(log1p(t.turn)-log1p(q.turn))
                    +abs(log1p(t.prompt_bytes)-log1p(q.prompt_bytes))
                    +abs(log1p(t.file_bytes or 0)-log1p(q.file_bytes or 0))
                    +abs(phase.demand(t)-want))
            if not ignore_design:
                cost += w.design_distance(d,o.design)
            examples.append((cost,o.task,o.y))
        work_y = w.aggregate(w.normalized(examples),w.ACTION+("tail_fresh","output","cache"))
        result.update(work_y)
        return w.accounting(result)

    def append_feedback(self,observations):
        return Structural(w.World.append_feedback(self,observations).rows)
