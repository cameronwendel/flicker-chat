"""Local packing decisions. Never include source text, query terms or file paths."""


class RequestPlan:
    def __init__(self, budget, half_life, window):
        self.budget = budget
        self.half_life = half_life
        self.window = window
        self.decisions = []

    def record(self, stage, action, reason, *, turn=None, before=None, after=None, **details):
        item = dict(stage=stage, action=action, reason=reason, **details)
        if turn is not None:
            item["turn"] = turn
        if after is not None:
            item.update(cost=after - before, room=self.budget.limit - before)
        self.decisions.append(item)

    def attempt(self, stage, reason, before, after, **details):
        fits = after <= self.budget.limit
        self.record(stage, "kept" if fits else "over budget", reason,
                    before=before, after=after, **details)
        return fits

    def summary(self, used, system, base, hot):
        return dict(version=1, half_life=self.half_life, window=self.window,
                    unit=self.budget.unit, limit=self.budget.limit, used=used,
                    remaining=self.budget.limit - used,
                    allocation=dict(system=system, input=base - system, recent=hot,
                                    evidence=used - base - hot),
                    decisions=self.decisions)
