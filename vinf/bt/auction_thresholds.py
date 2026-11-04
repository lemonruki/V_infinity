"""R91 reviewed pool baseline. Alerting does not reclassify or change fills."""
def evaluate(no_match,missing,other=0):
    if any(type(x) is not int or x<0 for x in (no_match,missing,other)):raise ValueError('invalid_count')
    reasons=[]
    if no_match>12:reasons.append('pool_no_auction_match_above_observed_daily_max_12')
    if missing>0:reasons.append('pool_missing_quote_expected_zero_rebalance_requires_manual_confirmation')
    if other>0:reasons.append('pool_unclassified_observation_requires_review')
    return dict(status='ALERT' if reasons else 'WITHIN_REFERENCE',reasons=reasons,baseline='R91_mainboard_non_ST_0926_primary_deduplicated_with_daily_reference',
                observed_reference_total=107,reference_daily_range=[0,12],reference_missing_quote=0,
                changes_execution_policy=False,no_match_is_suspended=False)
