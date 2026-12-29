// The squads with the most members
MATCH (s:streamer)-[:member]-(q:squad)
RETURN q.name, count(s) AS members
ORDER BY members DESC
LIMIT 10;

// The streamers with the highest average number of viewers
MATCH (s:streamer)
WHERE s.views_avg > 10
RETURN s.name, s.views_avg
ORDER BY s.views_avg DESC
LIMIT 10;

// What those ten streamers play
MATCH (s:streamer)-[e:plays]-(g:game)
WHERE s.name IN ["kingsleague", "evelone192", "thegrefg", "austinshow", "auronplay",
                 "ibai", "paulinholokobr", "elspreen", "adinross", "asmongold"]
RETURN *;
