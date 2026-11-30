# MarketLane Feature Dictionary

| Feature Name | Family | Lookback | Cutoff Availability | Zero/Unobserved Representation | Expected Signal |
|---|---|---|---|---|---|
| `orders_prev_6m` | Purchase History | Prior 6 calendar months (cutoff - 6m to cutoff) | status_updated_at < cutoff & order_status == 'DELIVERED' | 0 (no qualifying delivered orders in window) | Positive (+): Higher past order frequency signals strong habitual repeat purchasing. |
| `spend_prev_6m` | Purchase History | Prior 6 calendar months | status_updated_at < cutoff & order_items.line_total_inr | 0.0 INR | Positive (+): Higher customer monetary spend correlates with brand loyalty. |
| `avg_basket_value_prev_6m` | Purchase History | Prior 6 calendar months | spend_prev_6m / orders_prev_6m | 0.0 INR | Positive (+): Larger basket sizes indicate planned household replenishments. |
| `days_since_last_order` | Purchase History | All historical orders prior to cutoff | status_updated_at < cutoff | 365.0 days (capped default for never-purchased customers) | Negative (-): Greater latency since last purchase reflects customer disengagement/lapse. |
| `has_prior_purchase` | Purchase History | All history prior to cutoff | placed_at < cutoff & status_updated_at < cutoff | 0 (registered customer with zero completed orders) | Positive (+): Differentiates activated buyers from inactive signups. |
| `late_deliveries_prev_3m` | Fulfilment Experience | Prior 3 calendar months | deliveries.delivered_at < cutoff & days_late > 0 | 0 (no late deliveries) | Negative (-): Fulfilment delays inflict direct friction and drive churn. |
| `avg_days_late_prev_3m` | Fulfilment Experience | Prior 3 calendar months | delivered_at < cutoff & days_late | 0.0 days | Negative (-): Severity of logistics delay intensifies customer dissatisfaction. |
| `hist_late_delivery_rate` | Fulfilment Experience | Lifetime history up to cutoff | delivered_at < cutoff | 0.0 (no late deliveries or zero orders) | Negative (-): Chronic poor delivery reliability erodes repeat trust. |
| `tickets_prev_3m` | Support & Feedback | Prior 3 calendar months | support_tickets.opened_at < cutoff | 0 (no service tickets) | Negative (-): Product/service disputes signal severe friction. |
| `unresolved_tickets_at_cutoff` | Support & Feedback | Point-in-time snapshot as of 00:00 on 1st of month | opened_at < cutoff & (resolved_at is null OR resolved_at >= cutoff) | 0 (no open tickets) | Negative (-): Active friction prevents repeat ordering until resolved. |
| `avg_feedback_rating_prev_6m` | Support & Feedback | Prior 6 calendar months | customer_feedback.submitted_at < cutoff | 3.5 (neutral midpoint imputation) | Positive (+): Satisfied customers (4-5 stars) repurchase at higher rates. |
| `has_feedback_rating` | Support & Feedback | Prior 6 calendar months | submitted_at < cutoff | 0 (no feedback submitted) | Positive (+): Providing feedback reflects customer brand engagement. |
| `sessions_prev_1m` | Engagement & Outreach | Prior 1 calendar month (cutoff - 1m to cutoff) | app_sessions.started_at < cutoff (deduplicated) | 0 (no app/web visits in month) | Positive (+): High digital traffic directly precedes buying decisions. |
| `cart_events_prev_1m` | Engagement & Outreach | Prior 1 calendar month | app_sessions.started_at < cutoff | 0 (no cart additions) | Positive (+): High commercial purchase intent. |
| `outreach_prev_3m` | Engagement & Outreach | Prior 3 calendar months | service_outreach.contacted_at < cutoff | 0 (no outreach attempts) | Uncertain / Mixed: Prior outreach targeted high-risk customers. |
