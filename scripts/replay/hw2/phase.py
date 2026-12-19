"""Post-hoc structural cost model. Keep the frozen estimates and original label model intact."""
from __future__ import annotations

from dataclasses import replace
from math import log1p

if __package__:
    from . import world as w
else:
    import world as w


def demand(q):
    if q.reads is not None:
        return q.reads
    return 1 if q.file_bytes else None


class Phased(w.World):
    """Separate request envelope and conditional work. No personalization or ID features."""

    def parts(self,q,d,ignore_design=False):
        pool = [x for x in self.rows if x.design.protocol==d.protocol]
        session = [x for x in pool if (x.query.turn==1)==(q.turn==1)]
        if not session:
            raise w.Unsupported("no measurement for that session phase")
        requested = demand(q)
        if requested is None:
            match = [x for x in session if not demand(x.query)]
        else:
            match = [x for x in session if demand(x.query) is not None
                     and bool(demand(x.query))==bool(requested)]
        def similar(data):
            return ([x for x in data if x.design==d] or data) if not ignore_design else data
        return similar(session),similar(match or session),bool(match)

    def forecast(self,q,d,*,ignore_query=False,ignore_design=False):
        # Label forecasts are unchanged and are never adjusted using the evaluation outcome.
        old = super().forecast(q,d,ignore_query=ignore_query,ignore_design=ignore_design)
        if ignore_query:
            return old
        envelope,work,matched = self.parts(q,d,ignore_design)
        def similarity(x):
            return 0. if ignore_design else w.design_distance(d,x.design)
        def slot_distance(x):
            return (.55*abs(log1p(q.turn)-log1p(x.query.turn))
                    +1.3*abs(log1p(q.prompt_bytes)-log1p(x.query.prompt_bytes)) + similarity(x))
        # The question itself is billed on the first request. Later calls may reuse that
        # prefix, so here we do not charge the same prompt delta a second time.
        initial = w.normalized([(slot_distance(x),x.task,
                                  max(0,x.y["first_fresh"]+(q.prompt_bytes-x.query.prompt_bytes)/4))
                                 for x in envelope])
        estimate = dict(old)
        estimate["first_fresh"] = w.weighted((v,wt) for wt,v in initial)
        requested = demand(q)
        # Context length and activation cost are not transferable across unrelated sessions.
        # When an equivalent design lacks that work class, borrow from the same protocol.
        items = []
        for x in work:
            row = dict(x.y)
            if row["calls"]>1 and q.file_bytes is not None and x.query.file_bytes is not None:
                if demand(x.query)==requested and requested:
                    adjustment = (q.file_bytes-x.query.file_bytes)/4
                    row["tail_fresh"] = max(0,row["tail_fresh"]+adjustment)
            items.append((w.distance(q,x.query)+similarity(x),x.task,row))
        predicted = w.aggregate(w.normalized(items),w.ACTION+("tail_fresh","cache","output"))
        estimate.update(predicted)
        if requested==0 and not matched and d.protocol=="reader":
            # Tool-free query in a fresh read-only session, no comparable outcome.
            # One-call structural scenario only. No output length label is fabricated.
            for key in ("tools","load_tools","reads","errors","retries","tail_fresh","cache"):
                estimate[key] = 0
            estimate["calls"] = 1
        return w.accounting(estimate)

    def support(self,q,d):
        report = super().support(q,d)
        envelope,work,matched = self.parts(q,d)
        report.update(phase_examples=len(envelope),matched_demand=matched,
                      matched_borrowed=any(x.design!=d for x in work),
                      exact_work_tasks=len({x.task for x in work if matched and x.design==d}))
        return report

    def append_feedback(self,observations):
        return Phased(super().append_feedback(observations).rows)
