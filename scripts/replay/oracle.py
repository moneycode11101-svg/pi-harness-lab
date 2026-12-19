"""Slow integer reference for the measured ten-turn replay. No external I/O."""


def check_one(data, arm, candidate, scenario) -> list[int]:
    """Replay every request. The caller selects the arm by name."""
    _, trigger, keep_raw, keep_first, state, lookup, delta, log, price = candidate
    tail = (state, lookup, delta, log)
    seq = scenario['seq']
    scale = scenario['scale']
    reset = scenario['reset']
    refs = scenario['refs']
    ppm = scenario['ppm']
    if not seq or seq[0] != 0 or len(seq) != len(reset) or len(seq) != len(refs):
        raise ValueError('scenario lengths or first block')
    if min(keep_raw, keep_first, *tail, price) < 0 or not 0 <= ppm <= 1_000_000:
        raise ValueError('invalid retention or loss')
    rows = data['long'][arm]['rows']
    if len(rows) != 100 or any(not row['events'] for row in rows):
        raise ValueError('requires a fully metered 100-turn arm')

    # The input difference belongs to the source request even when blocks are
    # shuffled or repeated. Preserve the original per-turn tool count as well.
    base = sum(rows[0]['events'][0][:2])
    previous = base
    tape = []
    for row in rows:
        calls = []
        for f, c, o in row['events']:
            calls.append((f, c, o, f+c-previous))
            previous = f+c
        tape.append((row['tools'], calls))

    # Each set contains actual surviving records, including uncompressed ones.
    # A discarded record is never added back when a later fold is taken.
    present = [set() for _ in range(4)]
    growth = []
    ctx = base
    fresh = cache = out = calls = tools = folds = lost = missing = 0
    peak = compact_tokens = cold = eligible_cache = 0
    for j, source in enumerate(seq):
        if j and not 1 <= source <= 9:
            raise ValueError('invalid source block')
        fold = j > keep_raw and ctx >= trigger
        if fold:
            folds += 1
            boundary = max(0, j-keep_raw)
            records = 0
            for kind, surviving in enumerate(present):
                for t in tuple(surviving):
                    if t < boundary:
                        if t < keep_first or t >= boundary-tail[kind]:
                            records += 1
                        else:
                            surviving.remove(t)
            charge = (records*price+39)//40
            compact_tokens += charge
            ctx = base + sum(growth[boundary:]) + charge

        if j:
            t1, k1, t2, k2 = refs[j]
            absent = sum(t != j and t not in present[k] for t,k in ((t1,k1),(t2,k2)))
            lost += int(absent > 0)
            missing += absent

        start = ctx
        clear = fold or bool(reset[j])
        for i in range(source*10, source*10+10):
            count, events = tape[i]
            tools += count
            for f,c,o,increase in events:
                if j == 0:
                    ctx = f+c
                    read = c
                else:
                    read = 0 if clear or ctx < 1027 else ctx-3
                    eligible_cache += read
                    ctx += increase*scale
                clear = False
                calls += 1
                fresh += ctx-read
                cache += read
                out += o
                cold += int(read == 0)
                peak = max(peak,ctx)
        growth.append(ctx-start)
        for surviving in present:
            surviving.add(j)

    loss = eligible_cache*ppm//1_000_000
    return [fresh+loss, cache-loss, out, calls, tools, folds, lost, missing,
            peak, ctx, compact_tokens, cold]
