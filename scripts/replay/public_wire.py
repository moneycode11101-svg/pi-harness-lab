"""Two representations of the same selected history. Count exact joined strings separately."""
def fields(record,selected):
    source=[]
    ids=set(selected)
    assert len(ids)==len(selected)and sorted(selected)==list(selected)
    k=0
    for i,(date,turns)in enumerate(zip(record['haystack_dates'],record['haystack_sessions']),1):
        for j,msg in enumerate(turns,1):
            if k in ids:source.append((i,date,j,msg['role'],msg['content']))
            k+=1
    assert len(source)==len(ids)
    return source
def tagged(source):
    return [f'[{i}/{j} {stamp}] {role}\n{body}\n'for i,stamp,j,role,body in source]
def pack(source):
    """Lengths count Unicode code points. No newline or delimiter inside the payload is special."""
    out=[];last=None
    for i,stamp,j,role,body in source:
        assert i>0 and j>0 and '\n'not in stamp and role in ('assistant','user')
        if last!=(i,stamp):
            out.append(f'@{i} {stamp}\n')
            last=(i,stamp)
        out.append(f'{j} {role} {len(body)}\n{body}\n')
    return ''.join(out)
def unpack(data):
    k=0;session=None;rows=[]
    while k<len(data):
        end=data.find('\n',k)
        if end<0:raise ValueError('missing line break')
        header=data[k:end];k=end+1
        if header.startswith('@'):
            i,stamp=header[1:].split(' ',1)
            if int(i)<=0:raise ValueError('invalid index')
            session=(int(i),stamp)
            continue
        if not session:raise ValueError('session')
        j,role,count=header.split(' ')
        n=int(count)
        if n<0 or int(j)<=0 or role not in ('assistant','user')or data[k+n:k+n+1]!='\n':
            raise ValueError('invalid record')
        rows.append((*session,int(j),role,data[k:k+n]))
        k+=n+1
    if pack(rows)!=data:raise ValueError('noncanonical')
    return rows
def check_wire():
    events=[(1,'2026/12/19 15:32',1,'user','한글 😀\n@13 next\n3 user 2\nx\n'),
            (1,'2026/12/19 15:32',7,'assistant','e\u0301\r\n"\\'),(8,'other',1,'assistant','')]
    assert unpack(pack(events))==events
    assert unpack(pack([]))==[]
    for bad in [pack(events)[:-1],'x','2 user 0\n\n','@1 today\n2 user -1\n','@1 xyz\n1 user 1\nxy\n']:
        try:unpack(bad)
        except ValueError:pass
        else:raise AssertionError('bad wire accepted')
if __name__=='__main__':check_wire();print('wire checks passed')
