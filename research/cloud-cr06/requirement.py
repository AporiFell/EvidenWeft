"""Independent requirement-form adapter over the latest PrediLoom binary API."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'cloud-cr05'))
from replay import read, dump

DIMS=tuple(f'D{i}' for i in range(1,7))
NAMES=(*DIMS,'clock','native','can_resample','sparse_context','relation_path')
# Each row is a documented action profile, not an assertion of observed success.
PROFILES={
    'source_time':('catalog_search','multidimensional_evidence','D6 clock','T'),
    'native_original':('delivery_request','original_access','clock native',None),
    **{f'query_{d}':('evidence_search','multidimensional_evidence',
                    'D1 D3 clock' if d=='D3' else d+' clock',d) for d in DIMS},
    'evolution':('evidence_routes','spatial_relation_evidence','clock relation_path',None),
    'native_reference':('cr06:reference.py','research_remeasurement','D1 D2 D3 D4 D5 D6 clock can_resample','union'),
    'sparse_reference':('cr06:reference.py','research_remeasurement','D1 D2 D3 D4 D5 D6 clock can_resample sparse_context','T'),
    'range_reference':('cr06:reference.py','research_remeasurement','D1 D2 D3 clock can_resample','D1'),
}
TASKS=(
    ('stable',('D6',),((('D6',),'any','yes'),),(),()),
    ('residual_or_pair',('D1','D2'),((('D1','D2'),'any','yes'),),(),(('D2',2),)),
    ('two_attributes',('D1','D2'),((('D1','D2'),'all','yes'),),(),(('D2',2),)),
    ('gap_uncertain',('D5',),((('D5',),'any','unknown'),(('clock',),'any','yes')),(),()),
    ('exclude_sparse',('D2',),((('D2',),'any','yes'),),('sparse_context',),()),
    ('irrelevant_gap',('D3',),((('D3',),'any','yes'),(('D5',),'any','not_needed')),(),()),
    ('clock_and_no_relation_path',('clock','relation_path'),((('clock',),'any','yes'),(('relation_path',),'any','no')),(),()),
    ('three_way',('D1','D2','D4'),((('D1','D2','D4'),'any','yes'),),(),()),
    ('only_source',('native',),((('native',),'any','yes'),),(),()),
    ('conflicting',('native',),((('native',),'any','yes'),(('native',),'any','no')),(),()),
    ('range_or_path',('can_resample','relation_path'),((('can_resample','relation_path'),'any','yes'),),(),()),
    ('avoid_view_change',('D4','D2'),((('D4','D2'),'any','no'),),('sparse_context',),()),
)


def bytesize(value):
    return len(json.dumps(value,ensure_ascii=False,separators=(',',':')).encode())


def direct_filter(profiles,answers,excluded):
    selected=[]
    for k,flags in profiles.items():
        if any(d in flags for d in excluded):
            continue
        accepted=True
        for terms,op,response in answers:
            if response in ('unknown','not_needed'):
                continue
            available=(all if op=='all' else any)(t in flags for t in terms)
            accepted &= available==(response=='yes')
        if accepted:
            selected.append(k)
    return selected


def update(matrix,answers,excluded,pl):
    active=matrix.all
    for terms,op,response in answers:
        if len(terms)>3 or not terms or op not in ('any','all'):
            raise ValueError('Expected one to three terms and at most two OR operators')
        if response in ('unknown','not_needed'):
            continue
        if response not in ('yes','no'):
            raise ValueError('Unknown answer vocabulary')
        terms=tuple(NAMES.index(v) for v in terms)
        if op=='any':
            question=matrix.question(terms)
        else:
            mask=matrix.all
            for term in terms:
                mask &= matrix.columns[term]
            question=pl.Question(terms,mask)
        active=pl.remaining(active,[question],[int(response=='yes')])
    for d in excluded:
        active=pl.remaining(active,[matrix.question([NAMES.index(d)])],[0])
    return [matrix.ids[i] for i in pl.indices(active)]


def context_payload(cases,profiles,qualified,goals,priorities):
    output=[]
    for action in qualified:
        tool,branch,flags,pool=PROFILES[action]
        candidates=[] if pool is None else cases['matrix']['B_native'][pool]
        weights={}
        for d in goals:
            if d in candidates:
                item=candidates[d]
                weights[d]={k:item[k] for k in ('n','pass','unknown','weight','interval')}
        output.append({'action':action,'tool':tool,'branch':branch,'theory':sorted(profiles[action]),
                       'current_scope':{'source_sha256':cases['sha256'],'time_base':cases['time_base'],
                                        'scope':'full native windows','measurement_ref':pool,'weights':weights},
                       'optional_methods':['A_nominations','B_native','C_sparse','D_ranges'] if 'can_resample' in flags
                       else ['exact_native_delivery'] if 'native' in flags else ['call_the_documented_surface']})
    return {'options':output,'priority_annotations':dict(priorities),
            'limits':'Theoretical support and current measured content are separate. Unknown retains candidate access.'}


def run(prediloom,plugin,work,out):
    sys.path.insert(0,str(prediloom.resolve()))
    import prediloom as pl
    from pl02.domain import filter_capabilities
    binary={k:set(row[2].split()) for k,row in PROFILES.items()}
    matrix=pl.Matrix(NAMES,[[int(d in row) for d in NAMES] for row in binary.values()],ids=tuple(binary))
    register=read(plugin/'video_observer_offline060/capability_catalog.json')
    actual_tools=register['tools']
    assert all(tool in actual_tools or tool=='cr06:reference.py' for tool,_,_,_ in PROFILES.values())
    sample_cases=[read(work/'scored'/f'{name}.json.gz') for name in ('cr04-d-micro','cr04-d-simple-static','cr04-d-parallax')]
    outputs=[]
    for i,(key,goals,questions,excluded,priority) in enumerate(TASKS):
        direct=direct_filter(binary,questions,excluded)
        py=update(matrix,questions,excluded,pl)
        assert direct==py
        required=tuple(NAMES.index(terms[0]) for terms,_,ans in questions if len(terms)==1 and ans=='yes')
        denied=tuple(NAMES.index(terms[0]) for terms,_,ans in questions if len(terms)==1 and ans=='no')
        checked=all(len(terms)==1 or ans in ('unknown','not_needed') for terms,_,ans in questions)
        if checked:
            legacy=filter_capabilities([{"id":k,"support":v} for k,v in zip(matrix.ids,matrix.rows,strict=True)],required,
                                       (*denied,*[NAMES.index(x) for x in excluded]))
            assert set(legacy['matches'])==set(py)
        relevant_branches=sorted({PROFILES[m][1] for m,flags in binary.items() if any(d in flags for d in goals)})
        branch_surface=[m for m,p in PROFILES.items() if p[1] in relevant_branches]
        common={'visible_profiles':list(binary),'tools':actual_tools,
                'action_annotations':{k:{'tool':v[0],'scope':v[1],'theory':v[2]} for k,v in PROFILES.items()}}
        tree={'shown_branches':relevant_branches,'profiles':branch_surface,
              'tools':sorted({PROFILES[m][0] for m in branch_surface})}
        form={'questions':questions,'excluded':excluded,'requirements':goals,'candidates':py}
        dynamic=context_payload(sample_cases[i%len(sample_cases)],binary,py,goals,priority)
        direct_retain=lambda candidates:sum(k in candidates for k in direct)
        axes={}
        controls=[
            ('full_directory',list(binary),common,0,len(actual_tools)),
            ('capability_tree',branch_surface,tree,0,len(tree['tools'])),
            ('single_attribute_form',py,form|{'fields':[[t,op] for ts,op,_ in questions for t in ts]},
             sum(len(terms) for terms,_,_ in questions),len({PROFILES[k][0] for k in py})),
            ('compound_form',py,form,len(questions),len({PROFILES[k][0] for k in py})),
            ('weighted_form',py,form|dynamic,len(questions),len({PROFILES[k][0] for k in py})),
            ('direct_attribute_filter',direct,{'requirements':questions,'excluded':excluded,'candidates':direct},
             0,len({PROFILES[k][0] for k in direct}))]
        for mode,candidates,payload,fields,tools in controls:
            axes[mode]={'profiles':candidates,'displayed_tool_or_prototype_count':tools,
                        'displayed_profile_count':len(candidates),'qualified_kept':direct_retain(candidates),
                        'qualified_total':len(direct),'unqualified':len(set(candidates)-set(direct)),
                        'fields':fields,'basic_attributes':len(set(goals)|set(excluded)|{t for q,_,_ in questions for t in q}),
                        'bytes':bytesize(payload)}
        outputs.append({'task':key,'questions':questions,'explicit_excludes':excluded,
                        'unknown_count':sum(v=='unknown' for _,_,v in questions),
                        'not_needed_count':sum(v=='not_needed' for _,_,v in questions),
                        'qualified':direct,'results':axes,'weighted_example':dynamic,
                        'pl02_direct_tested':checked,'branches_inspected':len(relevant_branches)})
    path=Path(pl.__file__).parent
    dump(out,{'prediloom_api_git_sha':read(HERE/'method.json')['pins']['prediloom_api'],
            'core_model_sha256':sha256((path/'model.py').read_bytes()).hexdigest(),
            'runtime_directory_schema':register['schema_version'],'actual_tool_ids':sorted(actual_tools),
            'theoretical_profiles':{k:{'tool':PROFILES[k][0],'properties':sorted(v)} for k,v in binary.items()},
            'tasks':outputs,'models_run':0})


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('prediloom','plugin','work','out'):
        cli.add_argument(name,type=Path)
    a=cli.parse_args()
    run(a.prediloom,a.plugin,a.work,a.out)
