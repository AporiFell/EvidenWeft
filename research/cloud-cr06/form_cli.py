"""Read an explicit observation form and return optional source-bound evidence actions."""
import argparse
from pathlib import Path
import sys

from requirement import NAMES, PROFILES, context_payload, direct_filter, read, update, dump


def parse_form(doc):
    questions=[]
    for question in doc.get('questions',[]):
        terms=tuple(question['terms'])
        op=question.get('operator','any')
        response=question['answer']
        if not 1<=len(terms)<=3 or len(set(terms))!=len(terms) or set(terms)-set(NAMES):
            raise ValueError('Supply one to three distinct named basic attributes')
        if op not in ('all','any') or response not in ('yes','no','unknown','not_needed'):
            raise ValueError('Supply any/all and a recognized response')
        questions.append((terms,op,response))
    excluded=doc.get('excluded',[])
    goals=doc.get('weights_for',[])
    if set(excluded)-set(NAMES) or set(goals)-set((*NAMES,'D1_AND_D2','D1_OR_D2')):
        raise ValueError('Unknown field in exclusions or requested weights')
    priority=doc.get('priorities',{})
    if set(priority)-set(goals):
        raise ValueError('Priorities require a listed weight request')
    return questions,excluded,goals,priority


def main(prediloom,plugin,results,case,request,out):
    sys.path.insert(0,str(prediloom.resolve()))
    import prediloom as pl
    theoretical={k:set(row[2].split()) for k,row in PROFILES.items()}
    matrix=pl.Matrix(NAMES,[[int(d in flags) for d in NAMES] for flags in theoretical.values()],ids=tuple(theoretical))
    header=read(results/'sources.json')[case]
    data={'sha256':header['sha256'],'time_base':header['time_base'],'matrix':read(results/header['matrix'])}
    questions,excluded,goals,priorities=parse_form(read(request))
    chosen=update(matrix,questions,excluded,pl)
    assert chosen==direct_filter(theoretical,questions,excluded)
    payload=context_payload(data,theoretical,chosen,goals,list(priorities.items()))
    tools=read(plugin/'video_observer_offline060'/'capability_catalog.json')['tools']
    for profile in payload['options']:
        if profile['tool'] in tools:
            record=tools[profile['tool']]
            profile['tool_reference']={k:record[k] for k in ('summary','preconditions','limitations') if k in record}
        profile['measurement_audit_file']=header['measurements_and_delivery']
        profile['weight_matrix_file']=header['matrix']
    payload['condition_summary']={'unknown_answers':sum(ans=='unknown' for _,_,ans in questions),
                                  'explicit_exclusions':excluded,'matches':len(chosen)}
    payload['request_reproduced']=read(request)
    dump(out,payload)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('prediloom','plugin','results'):
        cli.add_argument(name,type=Path)
    cli.add_argument('case')
    cli.add_argument('request',type=Path)
    cli.add_argument('output',type=Path)
    a=cli.parse_args()
    main(a.prediloom,a.plugin,a.results,a.case,a.request,a.output)
