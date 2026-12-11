SELECT l_returnflag, l_linestatus, COUNT(*) AS count_order, SUM(l_quantity) AS sum_qty,
       SUM(l_extendedprice) AS sum_base_price, AVG(l_discount) AS avg_disc
FROM lineitem
WHERE l_shipdate <= DATE '1998-12-01' - INTERVAL '90' DAY
GROUP BY l_returnflag, l_linestatus
ORDER BY l_returnflag, l_linestatus
