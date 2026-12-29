"""Measure how often a squad member's recommendations point to the same squad."""

from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

LARGEST = 3


def main() -> None:
    graph = nx.read_graphml(Path(__file__).with_name("twitch.graphml"))
    members = defaultdict(set)
    recommended = defaultdict(list)
    for start, end, edge_type in graph.edges(data="edge_type"):
        if edge_type == "member":
            members[end].add(start)
        elif edge_type == "recommends":
            recommended[start].append(end)

    squadmates = defaultdict(set)
    for squad in members.values():
        for streamer in squad:
            squadmates[streamer] |= squad - {streamer}

    for squad in sorted(members, key=lambda squad: -len(members[squad]))[:LARGEST]:
        links = [end for streamer in members[squad] for end in recommended[streamer]]
        inside = sum(end in members[squad] for end in links)
        name = graph.nodes[squad]["name"]
        print(f"{name}: {len(members[squad])} members, {inside / len(links):.1%} inside")

    links = [(start, end) for start in squadmates for end in recommended[start]]
    inside = sum(end in squadmates[start] for start, end in links) / len(links)
    # By chance: every link picks a streamer in proportion to how often they are recommended.
    popularity = Counter(end for ends in recommended.values() for end in ends)
    chance = sum(
        len(recommended[streamer]) * sum(popularity[mate] for mate in mates)
        for streamer, mates in squadmates.items()
    ) / (len(links) * popularity.total())
    print(f"All {len(members)} squads: {inside:.1%} inside, {chance:.2%} expected by chance")


if __name__ == "__main__":
    main()
