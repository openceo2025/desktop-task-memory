"""Estimate a nightly workload using completed runs from the same machine."""
import math


KINDS = ('ocr','embedding','slm')


def _work(run, phase, kind, field):
    return run.get('capacity',{}).get('measured',{}).get(phase,{}).get(kind,{}).get(field,0)


def estimate_night(samples, workload, *, remaining, spent, elapsed_build):
    """Predict without granting permission to skip or terminate processing."""
    common = {'sample_count':len(samples),'remaining_budget_seconds':remaining,'elapsed_at_forecast_seconds':spent}
    if len(samples)<2:
        return {**common,'state':'collecting_samples'}

    def fixed(sample):
        observed = sample['phase_seconds']
        inference = sum(_work(sample,'verify',kind,'seconds') for kind in KINDS)
        return max(0.,observed['verify']-inference)+observed['publish']+_work(sample,'build','setup','seconds')

    fixed_seconds = max(fixed(sample) for sample in samples)
    after_fixed = max(0.,remaining-fixed_seconds)
    details = {**common,'fixed_remaining_seconds':fixed_seconds,'budget_after_fixed_seconds':after_fixed}
    graph_units = workload['graph_observations']
    extrapolated = False
    if not workload['reused_generation']:
        work_samples = [sample for sample in samples if not sample['capacity']['workload']['reused_generation']]
        if len(work_samples)<2:
            return {**details,'state':'collecting_changed_history_samples'}
        graph_rates = []
        for sample in work_samples:
            observations = sample['capacity']['workload']['graph_observations']
            if observations:
                model_seconds = sum(_work(sample,'build',kind,'seconds') for kind in (*KINDS,'setup'))
                graph_rates.append(max(0.,sample['phase_seconds']['build']-model_seconds)/observations)
        if graph_units and not graph_rates:
            return {**details,'state':'collecting_changed_history_samples'}
        graph_rate = max(graph_rates,default=0.)
        details['graph_seconds_per_observation'] = graph_rate
        details['estimated_graph_seconds'] = max(0.,graph_units*graph_rate-elapsed_build)
        if graph_rate>0:
            details['graph_observation_capacity'] = int(after_fixed/graph_rate)
        missing = False
        predictors = {'ocr':('changed_images',),'embedding':('changed_images','changed_inputs'),
                      'slm':('explanation_groups',)}
        for kind in KINDS:
            applicable = [key for key in predictors[kind] if workload.get(key,0)>0]
            if not applicable:
                continue
            costs = []
            rates = {key:[] for key in applicable}
            volumes = {key:[] for key in applicable}
            for sample in work_samples:
                calls = sum(_work(sample,phase,kind,'calls') for phase in ('build','verify'))
                seconds = sum(_work(sample,phase,kind,'seconds') for phase in ('build','verify'))
                if calls>0:
                    costs.append(seconds/calls)
                for key in applicable:
                    if delta:=sample['capacity']['workload'].get(key,0):
                        rates[key].append(calls/delta)
                        volumes[key].append(delta)
            projected = [workload[key]*max(rates[key]) for key in applicable if rates[key]]
            if not costs or not projected:
                missing = True
                continue
            cost = max(costs)
            requests = math.ceil(max(projected))
            extrapolated |= any(workload[key]>max(volumes[key],default=0) for key in applicable)
            details[f'{kind}_seconds_per_request'] = cost
            details[f'{kind}_estimated_requests'] = requests
            details[f'{kind}_estimated_seconds'] = cost*requests
            if cost>0:
                details[f'{kind}_request_capacity'] = int(after_fixed/cost)
        if missing:
            return {**details,'state':'collecting_inference_samples'}
    variable = details.get('estimated_graph_seconds',0.)+sum(details.get(f'{kind}_estimated_seconds',0.) for kind in KINDS)
    total = fixed_seconds+variable
    return {**details,'state':'estimated_extrapolated' if extrapolated else 'estimated','estimated_remaining_seconds':total,
            'estimated_total_seconds':spent+total,
            'estimated_headroom_seconds':max(0.,remaining-total),
            'estimated_over_budget_seconds':max(0.,total-remaining)}


def estimate_verification(samples, missing_embeddings, *, remaining, spent, elapsed_verify):
    """Refine the estimate once the candidate's uncached texts are known."""
    common = {'sample_count':len(samples),'remaining_budget_seconds':remaining,'elapsed_at_forecast_seconds':spent,
              'embedding_requests_pending':missing_embeddings}
    if len(samples)<2:
        return {**common,'state':'collecting_samples'}
    overhead = max(max(0.,sample['phase_seconds']['verify']-_work(sample,'verify','embedding','seconds')-elapsed_verify)
                   +sample['phase_seconds']['publish'] for sample in samples)
    details = {**common,'fixed_remaining_seconds':overhead}
    observed = [(calls,_work(sample,'verify','embedding','seconds')/calls) for sample in samples
                if (calls:=_work(sample,'verify','embedding','calls'))>0]
    if missing_embeddings and not observed:
        return {**details,'state':'collecting_inference_samples'}
    total = overhead+missing_embeddings*max((rate for _,rate in observed),default=0.)
    extrapolated = missing_embeddings>max((calls for calls,_ in observed),default=0)
    return {**details,'state':'estimated_extrapolated' if extrapolated else 'estimated','estimated_remaining_seconds':total,
            'estimated_total_seconds':spent+total,
            'estimated_headroom_seconds':max(0.,remaining-total),
            'estimated_over_budget_seconds':max(0.,total-remaining)}
