"""Navigation SR and interaction-readiness scoring at the first MANIP token."""
import json
from pathlib import Path
from benchmark_eval.relative_navigation_metrics import navigation_token_scores


def compute_relative_metrics(trajectory, client_result, evidence=None, *, navigation_diagnostics=None):
    if client_result.get('scope', 'nav') != 'nav':
        raise ValueError('This release supports navigation evaluation only')
    navigation = navigation_diagnostics or {}
    completed = client_result.get('status') == 'navigation_routes_completed_without_manipulation'
    success = completed and navigation.get('success') is True
    return dict(trajectory_id=trajectory.get('trajectory_id'), evaluation_mode='relative_navigation',
        success_protocol='first_MANIP_native_pose_v1', client_status=client_result.get('status'),
        client_sequence_completed=completed, pick_nav_sr=navigation.get('pick_nav_sr') is True,
        pick_nav_irr=navigation.get('pick_nav_irr'), place_nav_sr=navigation.get('place_nav_sr') is True,
        navigation_success=success, task_success=success, navigation_readiness=navigation,
        missing_evidence=list(navigation.get('missing_evidence', [])) if navigation_diagnostics is not None
                         else ['runtime/navigation_token_snapshots.json'])


def score_relative_episode(episode_dir, trajectory_path):
    root = Path(episode_dir)
    trajectory = json.loads(Path(trajectory_path).read_text())
    client_path = root/'client/result.json'
    client = json.loads(client_path.read_text()) if client_path.exists() else {}
    snapshots = root/'runtime/navigation_token_snapshots.json'
    navigation = navigation_token_scores(trajectory, json.loads(snapshots.read_text()) if snapshots.exists() else None)
    result = compute_relative_metrics(trajectory, client, navigation_diagnostics=navigation)
    if not client_path.exists():
        result['missing_evidence'].append('client/result.json')
    result['sources'] = dict(trajectory=str(trajectory_path), client=str(client_path), navigation_token_snapshots=str(snapshots))
    target = root/'relative_metrics.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False))
    temporary.replace(target)
    return result
