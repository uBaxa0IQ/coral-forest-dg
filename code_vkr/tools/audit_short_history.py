"""Read-only attribution of saved short-history forecasts. Zero training fits."""
from pathlib import Path
import sys
import zipfile
import joblib
import numpy as np
import pandas as pd

W=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(W/'src'))
from vkr_energy.study.common import read,write,digest,digest_file,now
from vkr_energy.real_transfer import balanced_days,complete_blocks,ausgrid_hourly
from vkr_energy.short_history import columns,offset,build

RUN=W/'runs/short_history_v2'
REPORT=W.parent/'vkr/results/short_history_v2'
OUT=REPORT/'diagnostic_v2'


def load(collection,ids):
    return pd.concat([pd.read_parquet(W/'data/short_history_v2/h24'/f'{collection}_{home}.parquet')
                      for home in sorted(ids)],ignore_index=True)


def leaves(node,path=()):
    if 'leaf_index' in node:
        yield node,path
    else:
        yield from leaves(node['left_child'],path+((node['split_feature'],node['threshold'],'<=',node.get('decision_type')),))
        yield from leaves(node['right_child'],path+((node['split_feature'],node['threshold'],'>',node.get('decision_type')),))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plan=read(W.parent/'vkr/results/real_transfer_pilot_v1/split_plan.json')
    selections=read(REPORT/'frozen_selections.json')
    summary=pd.read_csv(REPORT/'summary.csv')
    hashes={}
    # Independently validate all 72 stored errors and saved model/prediction receipts.
    for path in sorted((RUN/'predictions').glob('final_*.parquet')):
        receipt=read(RUN/'jobs'/f'{path.stem}.json')
        for kind,extension in [('models','joblib'),('predictions','parquet'),('statistics','csv')]:
            item=RUN/kind/f'{path.stem}.{extension}'
            if digest_file(item)!=receipt['hashes'][kind]:raise ValueError('Changed original artifact')
        frame=pd.read_parquet(path)
        actual=float(np.abs(frame.y-frame.prediction).sum()/frame.y.sum())
        np.testing.assert_allclose(actual,receipt['metrics']['wape'],rtol=0,atol=1e-12)
        hashes[path.name]=digest_file(path)
    if len(hashes)!=72:raise ValueError('Incomplete original predictions')
    target=load('lcl',plan['lcl']['targets'])
    target=complete_blocks(target[(target.issue>='2013-04-01T00:00:00Z')&(target.timestamp<='2013-07-01T00:00:00Z')]).reset_index(drop=True)
    leaf_records,attributions,home_errors,daily_errors,support_rows=[],[],[],[],[]
    inputs=columns(24)
    for portfolio in [11,29]:
        source=load('ausgrid',plan['ausgrid']['sources'][str(portfolio)])
        source=complete_blocks(source[source.timestamp<'2013-03-30T00:00:00Z'])
        train=balanced_days(source,plan['ausgrid']['sources'][str(portfolio)],32,f'final:{portfolio}')
        selection=selections[f'h24_ausgrid_{portfolio}']
        y=(train.y.to_numpy()-offset(train,selection['candidate']))/train.scale.to_numpy()
        train.assign(normalized_target=y).nlargest(30,'normalized_target')[
            ['home','issue','timestamp','y','scale','day_anchor','normalized_target']].to_csv(OUT/f'largest_training_targets_p{portfolio}.csv',index=False)
        source_days=train.drop_duplicates(['home','issue'])
        write(OUT/f'source_scale_p{portfolio}.json',dict(
            scale_quantiles=source_days.scale.quantile([0,.001,.01,.05,.5,1]).to_dict(),
            normalized_target_quantiles=pd.Series(y).quantile([0,.5,.99,.999,1]).to_dict(),
            fallback_days=int(source_days.scale_fallback.sum()),
            source_only_q01_floor=float(source_days.scale.quantile(.01))))
        tx=train[inputs];xx=target[inputs]
        lo,hi=tx.min(),tx.max()
        outside=(xx.lt(lo)|xx.gt(hi)).sum(axis=1)
        support_rows.append(dict(portfolio=portfolio,target_rows=len(target),rows_outside_any_marginal_range=int(outside.gt(0).sum())))
        for seed in [11,29]:
            key=f'final_h24_lcl_{portfolio}_{seed}_unseen'
            receipt=read(RUN/'jobs'/f'{key}.json')
            if digest(train[['home','issue','timestamp']].astype(str).values.tolist())!=receipt['train_hash']:
                raise ValueError('Training sample replay mismatch')
            saved=pd.read_parquet(RUN/'predictions'/f'{key}.parquet')
            known=pd.read_parquet(RUN/'predictions'/f'final_h24_lcl_{portfolio}_{seed}_known_own.parquet')
            for frame in [saved,known]:
                pd.testing.assert_frame_equal(frame[['home','issue','timestamp','y']].reset_index(drop=True),
                                              target[['home','issue','timestamp','y']].reset_index(drop=True))
            model=joblib.load(RUN/'models'/f'{key}.joblib')
            raw=model.predict(xx,num_threads=4)
            replay=np.maximum(0,raw*target.scale.to_numpy()+offset(target,selection['candidate']))
            np.testing.assert_allclose(replay,saved.prediction,rtol=0,atol=1e-12)
            error=np.abs(target.y.to_numpy()-replay)
            extra=error-np.abs(known.y.to_numpy()-known.prediction.to_numpy())
            stats=pd.DataFrame(dict(home=target.home.to_numpy(),issue=target.issue.to_numpy(),
                sum_y=target.y.to_numpy(),sum_abs=error,extra=extra))
            for grouping,records in [(['home'],home_errors),(['home','issue'],daily_errors)]:
                group=stats.groupby(grouping).sum().reset_index() if grouping==['home','issue'] else stats.drop(columns='issue').groupby(grouping).sum().reset_index()
                group['portfolio']=portfolio;group['seed']=seed;records.append(group)
            trees=model.booster_.dump_model()['tree_info']
            tree_max=[]
            for ti,tree in enumerate(trees):
                maximum=max(abs(n['leaf_value']) for n,_ in leaves(tree['tree_structure']))
                tree_max.append((maximum,ti))
            # All trees with a leaf update > 1 normalized unit are inspected, not retrained.
            extreme=[ti for maximum,ti in tree_max if maximum>1.]
            total_update=np.zeros(len(target))
            hit=np.zeros(len(target),dtype=bool)
            for ti in extreme:
                leaf_train=np.asarray(model.booster_.predict(tx,pred_leaf=True,start_iteration=ti,num_iteration=1,num_threads=4)).reshape(-1)
                leaf_test=np.asarray(model.booster_.predict(xx,pred_leaf=True,start_iteration=ti,num_iteration=1,num_threads=4)).reshape(-1)
                tree=trees[ti]
                for node,path in leaves(tree['tree_structure']):
                    if abs(node['leaf_value'])<=1:continue
                    source_mask=leaf_train==node['leaf_index'];test_mask=leaf_test==node['leaf_index']
                    part=train.loc[source_mask]
                    preceding=(model.booster_.predict(tx.loc[source_mask],num_iteration=ti,num_threads=4) if ti else np.zeros(source_mask.sum()))
                    residual=y[source_mask]-preceding
                    groups=part.groupby('home').size().to_dict()
                    row=dict(portfolio=portfolio,seed=seed,tree_one_based=ti+1,leaf=node['leaf_index'],
                        leaf_value=float(node['leaf_value']),recorded_bagging_leaf_count=node.get('leaf_count'),
                        full_training_rows=int(source_mask.sum()),source_homes=groups,
                        source_home_days=int(part.drop_duplicates(['home','issue']).shape[0]),
                        median_full_train_pre_tree_residual=float(np.median(residual)),
                        min_scale=float(part.scale.min()),maximum_normalized_target=float(y[source_mask].max()),
                        target_hits=int(test_mask.sum()),target_homes=sorted(target.loc[test_mask,'home'].unique().tolist()),
                        marginal_outside_hits=int((outside.gt(0)&test_mask).sum()),
                        path=[dict(feature=inputs[int(fi)],threshold=threshold,branch=branch,decision_type=decision)
                              for fi,threshold,branch,decision in path])
                    leaf_records.append(row)
                    part.assign(normalized_target=y[source_mask],pre_tree_residual=residual).to_parquet(
                        OUT/f'leaf_rows_p{portfolio}_s{seed}_t{ti+1}_l{node["leaf_index"]}.parquet',index=False)
                    total_update[test_mask]+=node['leaf_value'];hit|=test_mask
            # Counterfactual attribution only: remove these contributions from fixed saved trees.
            # Not a valid tuned control, and not an improvement claim.
            without=np.maximum(0,(raw-total_update)*target.scale.to_numpy()+offset(target,selection['candidate']))
            attributions.append(dict(portfolio=portfolio,seed=seed,original_wape=float(error.sum()/target.y.sum()),
                tree_contribution_removal_wape=float(np.abs(target.y.to_numpy()-without).sum()/target.y.sum()),
                affected_rows=int(hit.sum()),affected_home_days=int(target.loc[hit].drop_duplicates(['home','issue']).shape[0]),
                extra_abs_on_affected=float(extra[hit].sum()),total_extra_abs=float(extra.sum()),
                largest_prediction=float(replay.max()),largest_leaf=max(tree_max)[0]))
            pd.DataFrame(dict(home=target.home,issue=target.issue,timestamp=target.timestamp,y=target.y,
                prediction=replay,known_prediction=known.prediction,extra_abs=extra,
                extreme_leaf_hit=hit,removed_normalized_update=total_update,outside_marginal_features=outside)).to_parquet(
                    OUT/f'forecast_attribution_p{portfolio}_s{seed}.parquet',index=False)
            print(key,'replayed and traced',flush=True)
    home=pd.concat(home_errors);daily=pd.concat(daily_errors)
    home.to_csv(OUT/'by_home_seed.csv',index=False);daily.to_csv(OUT/'by_home_day_seed.csv',index=False)
    by=home.groupby('home')[['sum_y','sum_abs','extra']].mean().sort_values('extra',ascending=False)
    by.to_csv(OUT/'by_home_mean.csv')
    pd.DataFrame(attributions).to_csv(OUT/'tree_attribution.csv',index=False)
    write(OUT/'leaf_trace.json',leaf_records)
    write(OUT/'marginal_support.json',support_rows)
    # Verify physical source readings and feature reconstruction for implicated home 150.
    with zipfile.ZipFile(W/'data/ausgrid/ausgrid_mirror.zip') as archive:
        raw=pd.read_csv(archive.open('Solar home 2012-2013.csv'),skiprows=1,keep_default_na=False)
    source_raw=raw[raw.Customer.eq(150)]
    hourly=ausgrid_hourly(source_raw)
    ref=pd.read_parquet(W/'data/real_transfer_pilot_v1/ausgrid_150.parquet')
    rebuilt=build(hourly,ref,24,'Australia/Sydney')
    cached=pd.read_parquet(W/'data/short_history_v2/h24/ausgrid_150.parquet')
    pd.testing.assert_frame_equal(rebuilt,cached)
    source_raw[source_raw.date.eq('26/01/2013')].to_csv(OUT/'ausgrid150_publisher_rows_2013_01_26.csv',index=False)
    hourly[(hourly.timestamp>='2013-01-24')&(hourly.timestamp<'2013-01-27')].to_csv(OUT/'ausgrid150_hourly_episode.csv',index=False)
    target_rebuilds=[]
    for home_id in ['MAC003174','MAC004150','MAC001678']:
        hourly=pd.read_parquet(W/'data/cross_collection_v1/real_hourly_v1/lcl'/f'{home_id}.parquet')
        ref=pd.read_parquet(W/'data/real_transfer_pilot_v1'/f'lcl_{home_id}.parquet')
        rebuilt=build(hourly,ref,24,'Europe/London')
        cached=pd.read_parquet(W/'data/short_history_v2/h24'/f'lcl_{home_id}.parquet')
        pd.testing.assert_frame_equal(rebuilt,cached);target_rebuilds.append(home_id)
    write(OUT/'integrity.json',dict(prediction_artifacts_verified=72,metric_recalculations=72,
        exact_saved_model_replays=4,training_row_hashes_verified=4,
        raw_to_feature_rebuild_source=['150'],raw_to_feature_rebuild_targets=target_rebuilds,
        new_fits=0,threshold_normalized_leaf_output=1.,
        caution='Full training leaf membership differs from the bagging sample used to estimate each leaf; '
                'marginal support is not joint support. Tree removal is retrospective attribution only.'))
    write(OUT/'provenance.json',dict(script_sha256=digest_file(__file__),prediction_hashes=hashes,created_at_utc=now(),fits=0))
    print(pd.DataFrame(attributions).to_string(index=False),flush=True)


if __name__=='__main__':main()
