"""Read-only acceptance judgement. Missing artifacts=2, bad artifacts=1."""
from pathlib import Path
import hashlib,json,sys
import xml.etree.ElementTree as ET
REQUIRED=('test_real_executor_no_match_backfills_and_matches_actual_engine',
 'test_all_changed_runtime_imports_are_exact_local_PR_candidates',
 'test_missing_quote_skips_and_backfills_without_blocking_account','test_deferred_sell_persists_then_sells_once_on_next_nonrebalance_am',
 'test_retry_nonrebalance_PM_does_not_double_apply_events','test_AM_crosscheck_does_not_read_same_day_1650_future_rows',
 'test_D3_pool_threshold_twelve_thirteen_and_one_missing','test_real_fill_am_two_accounts_uses_book_backfill_and_appends_once',
 'test_six_missing_APIs_are_present_and_known_old_failure_is_detected','test_B_table_and_D01_D02_exact_candidate_sources',
 'test_exact_ID_updates_open_target_not_first_closed_match')
REQUIRED+=('test_missing_or_presumed_sell_defers_while_other_trades_continue',
 'test_presumed_continuing_requires_prior_full_S_and_valid_zero_empty_packet',
 'test_repeated_missing_sell_keeps_book_and_does_not_stop_account',
 'test_null_nav_chain_phase_restore_and_final_zero_are_compatible',
 'test_notifications_read_plans_not_pending_fills',
 'test_r9_raw_observer_preserves_null_without_numeric_cast',
 'test_known_unapproved_review_gate_cannot_start_real_work',
 'test_shadow_runtime_union_includes_new_modules_and_keeps_production_bytes')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def judge(root):
 root=Path(root);target=root/'ACCEPTANCE.json'
 if not target.exists():return dict(status='NOT_READY',missing=str(target))
 try:
  proof=json.loads(target.read_text('utf-8'))
  if proof.get('compile_exit')!=0 or any(proof.get(m,{}).get('exit_code')!=0 for m in ('normal','strict')):return dict(status='FAIL',reason='compile_or_test_exit')
  for m in ('normal','strict'):
   item=proof[m]
   for key in ('stdout','stderr','junit','imports'):
    if not Path(item[key]['path']).exists():return dict(status='NOT_READY',missing=item[key]['path'])
    if sha(item[key]['path'])!=item[key]['sha256']:return dict(status='FAIL',reason='raw_identity_changed')
   suites=ET.parse(item['junit']['path']);cases=suites.findall('.//testcase')
   if not cases or any(c.find(x) is not None for c in cases for x in ('failure','error','skipped')):return dict(status='FAIL',reason='failing_or_skipped_case')
   names=[c.attrib['name'] for c in cases]
   if any(not any(n.startswith(expected) for n in names) for expected in REQUIRED):return dict(status='FAIL',reason='required_invariant_missing')
   matrix='test_real_executor_no_match_backfills_and_matches_actual_engine'
   if any(matrix+'['+flag+']' not in names for flag in ('False','True')):return dict(status='FAIL',reason='all_switches_matrix_missing')
  for item in proof['compiled']:
   if not Path(item['path']).exists():return dict(status='NOT_READY',missing=item['path'])
   if sha(item['path'])!=item['sha256']:return dict(status='FAIL',reason='source_changed_after_compile')
  return dict(status='PASS',scope='synthetic R93 revision of PR46; no real registry or two-day shadow run',production_deployed=False)
 except (KeyError,ValueError,OSError,ET.ParseError,TypeError) as e:return dict(status='FAIL',reason=type(e).__name__+':'+str(e))
if __name__=='__main__':
 result=judge(Path(__file__).resolve().parent);print(json.dumps(result,ensure_ascii=False));raise SystemExit({'PASS':0,'FAIL':1,'NOT_READY':2}[result['status']])
