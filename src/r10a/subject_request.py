"""Literal request-to-screen role bindings; absent roles remain unspecified."""
import re

from .skill_effects import _SUBJECT_LABELS, calendar_date, normalized


def request_subject(goal):
    """Return source-bound roles, {} for none, None when ambiguous.

    A request need not name every screen field. Explicit role/value pairs and
    bounded Japanese person/date phrases are supported. Pronouns and relative
    dates are unresolved rather than filled from an old recording.
    """
    text=str(goal);result={}
    aliases=sorted(((label,role) for role,labels in _SUBJECT_LABELS.items() for label in labels),
                   key=lambda pair:len(pair[0]),reverse=True)
    alternatives='|'.join('(?P<label%d>%s)'%(i,re.escape(label)) for i,(label,_) in enumerate(aliases))
    prefix=r'(?<![\w])(?:'+alternatives+r')\s*[:：=＝]\s*'
    pattern=re.compile(prefix+r'(?P<value>(?:[^,;、；\n\[\]()]+|\([^()\n]*\))+)',re.I)
    def add(role,value,start,end):
        value=normalized(value.strip().strip('\"\u0027「」『』'))
        if role=='date':value=calendar_date(value)
        if not value or value in ('本人','私','自分','me','myself'):return False
        if role in result:return result[role]=={'value':value,'span':[start,end]}
        result[role]={'value':value,'span':[start,end]};return True
    matches=list(pattern.finditer(text))
    if len(matches)!=len(list(re.finditer(prefix,text,re.I))):return None
    for match in matches:
        name=next(key for key,value in match.groupdict().items() if key.startswith('label') and value is not None)
        _,role=aliases[int(name.removeprefix('label'))]
        if not add(role,match.group('value'),match.start('value'),match.end('value')):return None
    masked=list(text)
    for match in re.finditer(r'「[^」]*」|『[^』]*』|"[^"\n]*"',text):
        masked[match.start():match.end()]=' '*len(match.group())
    remaining=''.join(masked)
    if re.search(r'(?:今日|昨日|明日)(?:の|分)|\b(?:today|yesterday|tomorrow)\b',remaining,re.I):return None
    date=r'\d{4}(?:[-/]\d{1,2}[-/]\d{1,2}|年\d{1,2}月\d{1,2}日)(?:[（(][月火水木金土日](?:曜|曜日)?[）)])?'
    person=re.compile(r'(?P<person>[^\s、,。;；「」『』\[\]:：の]+)\s*の\s*(?:(?P<date>'+date+r')\s*の\s*)?(?:勤怠|勤務|日報|申請|業務記録)')
    for match in person.finditer(remaining):
        value=text[match.start('person'):match.end('person')]
        role='date' if calendar_date(value) else 'person'
        if not add(role,value,match.start('person'),match.end('person')):return None
        if match.group('date') and not add('date',match.group('date'),match.start('date'),match.end('date')):return None
    for match in re.finditer(r"(?P<person>[\w.-]+)['’]s\s+(?:attendance|timesheet|work\s+log|daily\s+report)\b",remaining,re.I):
        if not add('person',match.group('person'),match.start('person'),match.end('person')):return None
    for match in re.finditer(r'(?:attendance|timesheet|work\s+log|daily\s+report)\s+for\s+(?P<person>[A-Za-z][\w.-]*)',remaining,re.I):
        if not add('person',match.group('person'),match.start('person'),match.end('person')):return None
    for match in re.finditer(r'(?:対象日|勤務日|作業日|日付)(?:が|は|を)?\s*(?P<date>'+date+r')',remaining):
        if not add('date',match.group('date'),match.start('date'),match.end('date')):return None
    for match in re.finditer(r'(?P<date>'+date+r')\s*の',remaining):
        if not add('date',match.group('date'),match.start('date'),match.end('date')):return None
    if re.search(r'(?:対象日|勤務日|作業日|日付)(?:が|は|を)?\s*(?:今日|昨日|明日|today|yesterday|tomorrow)',remaining,re.I):return None
    return result


def request_matches_context(goal,context):
    requested=request_subject(goal)
    if requested is None:return False
    subject=context.get('subject_identity',{}) if isinstance(context,dict) else {}
    if subject.get('status')=='ambiguous':return False
    if not requested:return True
    fields=subject.get('fields',[])
    if subject.get('status')!='observed' or not fields:return False
    by_role={f.get('role'):f.get('value') for f in fields}
    if len(by_role)!=len(fields):return False
    return all(by_role.get(role)==item['value'] for role,item in requested.items())
