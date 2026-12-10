"""Literal, typed field assignments. Roles never come from value order."""
import re
import unicodedata
from datetime import date

VERSION='field-role-bindings-v2'
ALIASES={
    'start_time':('出勤時刻','出勤時間','始業時刻','始業','出勤','clock in','start time','start'),
    'end_time':('退勤時刻','退勤時間','終業時刻','終業','退勤','clock out','end time','end'),
    'target_date':('対象日','勤務日','target date','work date'),
    'application_date':('申請日','application date','request date'),
}
TYPES={'start_time':'time','end_time':'time','target_date':'date','application_date':'date'}


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC',str(text)).casefold().split())


def field_role(label):
    key=normalize(label).strip(' :：.=')
    for role,aliases in ALIASES.items():
        if key.replace(' ','') in {normalize(alias).replace(' ','') for alias in aliases}:return role
    return 'label:'+key if key else 'unknown'


def typed_value(value,kind):
    text=normalize(value)
    if kind=='time':
        # Screen OCR can drop or misread the separator of a visible time
        # (Japanese WinRT read "08:07" as "0807" and "09:11" as "09・11").
        # Accept exactly hours and minutes; the digits themselves stay exact.
        match=re.fullmatch(r'(\d{1,2}):(\d{2})|(\d{1,2})[;. ・·](\d{2})|(\d{2})(\d{2})',text)
        if match:match=[None,*(group for group in match.groups() if group is not None)]
        if not match or int(match[1])>23 or int(match[2])>59:return None
        return '%02d:%02d'%(int(match[1]),int(match[2]))
    if kind=='date':
        # The same OCR reads a date hyphen as a long vowel mark or dash.
        text=re.sub('[ー−–]','-',text)
        match=re.fullmatch(r'(\d{4})(?:[-/](\d{1,2})[-/](\d{1,2})|年(\d{1,2})月(\d{1,2})日)',text)
        if not match:return None
        try:return date(int(match[1]),int(match[2] or match[4]),int(match[3] or match[5])).isoformat()
        except ValueError:return None
    if kind=='number':
        return text if re.fullmatch(r'[+-]?\d+(?:\.\d+)?',text) else None
    return str(value) if isinstance(value,str) and 0<len(value)<=4096 else None


def infer_type(role,value):
    return TYPES.get(role,'string')


def request_assignments(text,labels=()):
    """Exact source spans, including unquoted time/date and known field labels.

    Unknown text is not interpreted by a cloud model or paired by position.
    Duplicate role assignments are ambiguous even if their values are equal.
    """
    text=str(text);pairs=[(label,role) for role,aliases in ALIASES.items() for label in aliases]
    pairs += [(label,field_role(label)) for label in labels if label]
    pairs=sorted(set(pairs),key=lambda item:len(item[0]),reverse=True)
    if not pairs:return []
    alternatives='|'.join(re.escape(label) for label,_ in pairs)
    roles={normalize(label):role for label,role in pairs}
    literal=r'(?:「[^」]+」|『[^』]+』|"[^"\n]+"|\d{4}(?:[-/]\d{1,2}[-/]\d{1,2}|年\d{1,2}月\d{1,2}日)|\d{1,2}[:：]\d{2}|[+-]?\d+(?:\.\d+)?)'
    pattern=re.compile(r'(?<![A-Za-z0-9_])(?P<label>'+alternatives+r')\s*(?:(?:は|を|に|が|at)\s*)?[:：=＝]?\s*(?P<value>'+literal+r')(?![\d:：./A-Za-z])',re.I)
    result=[];seen=set()
    for match in pattern.finditer(text):
        role=roles[normalize(match['label'])];raw=match['value'];value=raw
        start,end=match.span('value')
        if raw[0] in '「『"':value=raw[1:-1];start+=1;end-=1
        kind=infer_type(role,value);canonical=typed_value(value,kind)
        # OCR separator tolerance is for screen reads only; a request stays literal.
        if kind=='time' and not re.fullmatch(r'\d{1,2}[:：]\d{2}',value):canonical=None
        if role in seen or canonical is None:raise ValueError('入力欄の役割・型・値が曖昧です。')
        seen.add(role)
        result.append({'role':role,'value_type':kind,'value':value,'canonical_value':canonical,
            'source':'request','span':[start,end],'literal':text[start:end],
            'label_span':list(match.span('label')),'field_label':match['label']})
    return result


def matching_values(field,values,*,field_count=1):
    role=field.get('role','unknown');kind=field.get('value_type','string')
    labelled=[v for v in values if v.get('role')==role and role!='unknown'
              or v.get('field_id') and v.get('field_id')==field.get('field_id',field.get('id'))]
    if not labelled and not any(v.get('role') for v in values) and field_count==1:
        labelled=[v for v in values if not v.get('role')]
    return [v for v in labelled if typed_value(v.get('value'),kind) is not None]


def physical_fields_match(fields,values):
    roles=[f.get('role','unknown') for f in fields]
    for field in fields:
        if roles.count(field.get('role','unknown'))>1 and not any(
            v.get('field_id')==field.get('field_id') for v in values):return False
        matches=matching_values(field,values,field_count=len(fields))
        unique={typed_value(v['value'],field.get('value_type','string')) for v in matches}
        if len(unique)!=1 or typed_value(field['value'],field.get('value_type','string')) not in unique:return False
    return True
