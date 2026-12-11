SELECT COUNT(*) AS n, SUM(l_extendedprice) AS total
FROM lineitem
WHERE l_shipdate BETWEEN DATE '1995-01-01' AND DATE '1995-06-30'
  AND l_discount >= 0.03
  AND l_quantity BETWEEN 10 AND 30
  AND l_tax <= 0.04
  AND l_partkey < 1000
