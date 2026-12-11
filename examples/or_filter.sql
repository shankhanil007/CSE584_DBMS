SELECT l_shipmode, COUNT(*) AS n
FROM lineitem
WHERE (l_shipmode = 'AIR' OR l_shipmode = 'MAIL') AND NOT l_returnflag = 'R'
GROUP BY l_shipmode
