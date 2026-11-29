"""Compare timing phases of completed Bell originals without using outcome fields."""
import json
from datetime import datetime, timezone
from pathlib import Path

custody=Path('/content/bell_final_custodian_wsp')
study=json.loads((custody/'public-commitment.json').read_text())['study_id']
base=custody/'results'/study/'held_out/original'
rows=[]
for item in base.glob('*/click_bell/rollouts/*/episode.json'):
    root=item.parents[3]
    if not (root/'summary.json').is_file() or not (item.parent/'atlas.json').is_file():
        continue
    ep=json.loads(item.read_bytes())
    atlas=json.loads((item.parent/'atlas.json').read_bytes())
    start=json.loads((root/'run.json').read_bytes())['started_utc']
    with (item.parent/'trajectory.jsonl').open() as raw:
        calls=[row for row in map(json.loads,raw) if row.get('event')=='policy_chunk']
    assert len(calls)==ep['policy_queries']
    stages={'expert':atlas['expert_elapsed_s'],'rollout':ep['elapsed_s'],
            'queries_and_transport':sum(r['round_trip_s'] for r in calls)}
    assert 0<=stages['queries_and_transport']<=stages['rollout']
    stages['execution_render_and_capture']=stages['rollout']-stages['queries_and_transport']
    rows.append({'begin':datetime.fromisoformat(start),'end':datetime.fromisoformat(ep['completed_utc']),**stages})
assert len(rows)>=10
wall=(max(row['end'] for row in rows)-min(row['begin'] for row in rows)).total_seconds()
results={
 'sampled_at_utc':datetime.now(timezone.utc).isoformat(timespec='seconds'),
 'original_commits':len(rows),
 'average_wall_time_per_scene_seconds':wall/len(rows),
 'average_expert_setup_and_check_seconds':sum(row['expert'] for row in rows)/len(rows),
 'average_policy_and_transport_seconds':sum(row['queries_and_transport'] for row in rows)/len(rows),
 'average_rollout_other_seconds':sum(row['execution_render_and_capture'] for row in rows)/len(rows),
 'unattributed_startup_io_and_between_scene_seconds':(wall-sum(row['expert']+row['rollout'] for row in rows))/len(rows),
 'scope':'Seed-free timing only. Policy calls include client/transport; rollout remainder includes simulator and video/telemetry. No outcomes used.'
}
print('WSP_BELL_ACTUAL_WALLTIME',json.dumps(results,sort_keys=True),flush=True)
