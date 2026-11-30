-- 05_mule_device_graph.sql
-- Mule-ring graph: entities where >=3 distinct users collide on one
-- device_id or one ip_subnet (spec item 1a: >=4 users per device is the
-- strong case; 3 is the wider watchlist threshold).
-- Output is one row per flagged entity, tagged by entity type.
SELECT 'device' AS entity_type, device_id AS entity, MIN(ip_subnet) AS ip_subnet,
       COUNT(DISTINCT user_id) AS distinct_users,
       COUNT(*) AS txn_count,
       MIN(CAST(txn_ts AS TIMESTAMP)) AS first_ts,
       MAX(CAST(txn_ts AS TIMESTAMP)) AS last_ts
FROM txns
GROUP BY device_id
HAVING COUNT(DISTINCT user_id) >= 3
UNION ALL
SELECT 'ip_subnet', ip_subnet, ip_subnet,
       COUNT(DISTINCT user_id), COUNT(*),
       MIN(CAST(txn_ts AS TIMESTAMP)), MAX(CAST(txn_ts AS TIMESTAMP))
FROM txns
GROUP BY ip_subnet
HAVING COUNT(DISTINCT user_id) >= 3
ORDER BY distinct_users DESC, txn_count DESC, entity;
