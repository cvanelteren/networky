use networky::{
    Matching, MatchingError, Network, bipartite_coloring, bipartite_max_weight_matching,
    bipartite_maximum_matching, greedy_weighted_matching, is_bipartite, max_weight_matching,
    maximum_cardinality_matching, min_edge_cover,
};
use serde::Deserialize;

const NX35_MATCHING_FIXTURES: &str = r#"{"bipartite_matchings":[{"name":"bip_0","n":21,"edges":[[2,10,11.0],[2,13,1.0],[4,19,15.0],[5,7,6.0],[6,14,16.0],[6,17,16.0],[6,18,17.0],[7,14,17.0],[7,18,3.0],[8,9,2.0],[8,10,14.0],[9,19,13.0],[13,18,16.0],[14,15,4.0],[14,20,16.0],[15,19,5.0],[17,20,6.0]],"max_card":7,"free_weight":83.0,"maxc_card":7,"maxc_weight":82.0},{"name":"bip_1","n":13,"edges":[[0,1,-1.0],[0,7,6.0],[1,12,10.0],[2,3,3.0],[3,4,5.0],[4,9,-1.0],[5,9,11.0],[6,8,10.0],[6,9,6.0],[7,9,2.0],[11,12,0.0]],"max_card":5,"free_weight":42.0,"maxc_card":5,"maxc_weight":42.0},{"name":"bip_2","n":8,"edges":[[0,6,-0.6565],[1,5,-0.5376],[2,3,3.6426],[3,4,-3.3788],[5,6,0.3954],[6,7,-2.0186]],"max_card":3,"free_weight":4.038,"maxc_card":3,"maxc_weight":2.4485},{"name":"bip_3","n":9,"edges":[[0,2,2.0],[0,4,1.0],[2,5,5.0],[2,6,1.0],[2,8,1.0],[3,4,1.0],[4,8,0.0]],"max_card":2,"free_weight":6.0,"maxc_card":2,"maxc_weight":6.0},{"name":"bip_4","n":14,"edges":[[0,3,8.0],[0,6,12.0],[0,11,16.0],[1,6,18.0],[1,11,4.0],[2,3,6.0],[2,10,9.0],[2,11,6.0],[2,12,18.0],[2,13,7.0],[3,5,18.0],[3,7,15.0],[3,8,8.0],[4,6,9.0],[4,10,6.0],[4,11,10.0],[4,12,7.0],[4,13,6.0],[5,6,10.0],[5,10,17.0],[5,12,16.0],[6,8,8.0],[7,9,5.0],[7,10,3.0],[7,12,10.0],[7,13,14.0],[8,9,4.0],[8,10,1.0],[8,11,4.0],[8,13,4.0]],"max_card":7,"free_weight":94.0,"maxc_card":7,"maxc_weight":94.0},{"name":"bip_5","n":16,"edges":[[0,3,15.0],[0,4,6.0],[0,9,9.0],[0,15,-2.0],[1,2,14.0],[1,3,-7.0],[1,4,7.0],[1,5,9.0],[1,6,-9.0],[1,9,-7.0],[1,10,-10.0],[1,14,0.0],[2,8,-9.0],[2,12,-3.0],[3,8,15.0],[4,8,14.0],[5,13,-8.0],[6,8,12.0],[6,11,5.0],[6,13,9.0],[7,8,9.0],[7,11,-2.0],[7,12,-4.0],[8,9,-2.0],[8,14,8.0],[8,15,13.0],[9,11,0.0],[9,13,9.0],[10,11,5.0],[12,14,3.0],[13,15,14.0]],"max_card":6,"free_weight":65.0,"maxc_card":6,"maxc_weight":65.0},{"name":"bip_6","n":24,"edges":[[0,9,-1.0065],[0,14,6.371],[0,18,1.7691],[0,19,-1.7038],[1,12,-2.6405],[1,13,-1.1847],[1,16,0.5635],[2,12,2.2847],[2,23,3.7653],[3,10,4.5168],[3,16,-0.7073],[4,14,2.7248],[4,18,-4.5519],[4,19,2.4777],[5,7,5.0689],[5,8,6.1865],[5,12,5.0148],[5,22,7.3811],[6,7,8.3898],[6,13,4.6321],[7,9,-1.097],[7,18,-4.597],[8,9,8.0538],[8,18,-1.2586],[8,20,2.9901],[10,18,3.981],[11,12,8.458],[12,14,8.4958],[14,17,-3.2829],[14,23,0.853],[15,19,4.2199],[15,20,6.1447],[16,19,-0.6613],[18,21,9.9624],[18,22,9.1067],[19,21,7.6883],[19,23,1.466],[20,23,0.4038]],"max_card":11,"free_weight":66.0841,"maxc_card":11,"maxc_weight":66.0841},{"name":"bip_7","n":17,"edges":[[1,4,5.0],[1,5,-5.0],[1,7,0.0],[1,10,2.0],[1,11,1.0],[1,13,1.0],[3,4,1.0],[3,5,2.0],[3,7,5.0],[3,11,2.0],[3,13,2.0],[3,15,-5.0],[4,9,1.0],[5,12,0.0],[7,9,1.0],[8,9,1.0],[9,10,2.0],[9,11,1.0],[9,14,2.0],[10,12,0.0],[11,12,0.0],[12,14,1.0],[12,15,2.0]],"max_card":4,"free_weight":14.0,"maxc_card":4,"maxc_weight":14.0},{"name":"bip_8","n":10,"edges":[[0,2,8.0],[0,6,7.0],[1,7,15.0],[5,7,2.0],[6,7,6.0]],"max_card":2,"free_weight":23.0,"maxc_card":2,"maxc_weight":23.0},{"name":"bip_9","n":12,"edges":[[0,4,7.0],[0,5,0.0],[0,11,-5.0],[1,7,15.0],[2,6,-5.0],[2,8,-9.0],[3,9,10.0],[4,8,3.0],[4,10,2.0],[6,9,-6.0]],"max_card":5,"free_weight":32.0,"maxc_card":5,"maxc_weight":23.0},{"name":"bip_10","n":15,"edges":[[0,2,0.5871],[1,5,5.0119],[1,13,4.9262],[2,10,6.7087],[3,10,-0.1902],[3,14,8.0313],[5,8,9.0788],[5,11,8.4607],[5,14,1.3681],[6,12,-0.926],[7,10,1.38],[7,11,4.7956],[11,12,1.524],[13,14,-1.311]],"max_card":6,"free_weight":33.5406,"maxc_card":6,"maxc_weight":32.6146},{"name":"bip_11","n":4,"edges":[[0,2,5.0],[0,3,1.0],[1,3,1.0]],"max_card":2,"free_weight":6.0,"maxc_card":2,"maxc_weight":6.0},{"name":"bip_12","n":19,"edges":[[0,3,13.0],[0,5,20.0],[0,7,4.0],[0,8,16.0],[0,9,19.0],[0,14,8.0],[1,4,9.0],[1,17,8.0],[1,18,3.0],[2,11,2.0],[2,12,2.0],[2,13,8.0],[2,18,4.0],[3,12,8.0],[3,13,4.0],[4,5,9.0],[4,9,17.0],[5,11,3.0],[5,12,15.0],[5,17,20.0],[6,12,5.0],[6,15,6.0],[7,11,3.0],[7,13,13.0],[7,16,13.0],[8,12,15.0],[8,17,9.0],[8,18,16.0],[9,11,11.0],[9,15,18.0],[9,17,8.0],[10,12,17.0],[10,13,19.0],[10,15,18.0],[10,16,14.0],[11,14,19.0],[14,17,4.0],[14,18,20.0]],"max_card":9,"free_weight":133.0,"maxc_card":9,"maxc_weight":133.0},{"name":"bip_13","n":14,"edges":[[0,4,14.0],[0,13,-5.0],[1,5,-5.0],[2,4,-5.0],[2,13,-5.0],[3,5,-9.0],[3,13,0.0],[4,7,6.0],[4,9,7.0],[4,10,4.0],[5,7,8.0],[5,8,-6.0],[5,9,2.0],[5,11,-8.0],[10,13,-6.0],[11,13,7.0]],"max_card":3,"free_weight":29.0,"maxc_card":3,"maxc_weight":29.0},{"name":"bip_14","n":14,"edges":[[0,8,-0.4704],[0,12,-0.2443],[1,6,2.2802],[1,10,1.0441],[1,13,1.7424],[2,10,0.1482],[3,10,6.6606],[3,13,1.4295],[4,6,3.1219],[4,9,3.9049],[4,13,-2.4289],[5,7,3.7024],[5,8,-2.2352],[5,11,2.1118],[5,12,7.3507],[6,7,-2.3503],[6,8,5.5293],[6,11,-0.9408],[7,10,3.736],[8,10,-1.5722],[9,11,6.3948],[10,12,0.903],[11,13,7.2028],[12,13,-0.3138]],"max_card":6,"free_weight":30.6483,"maxc_card":6,"maxc_weight":26.9288},{"name":"bip_15","n":20,"edges":[[0,4,2.0],[0,16,1.0],[1,3,-5.0],[1,8,5.0],[1,15,1.0],[3,13,2.0],[3,18,2.0],[4,19,2.0],[5,9,2.0],[5,13,1.0],[5,14,2.0],[6,13,2.0],[7,14,0.0],[7,16,1.0],[7,18,2.0],[8,14,1.0],[8,18,2.0],[9,10,-5.0],[9,15,0.0],[10,13,1.0],[11,17,2.0],[14,15,2.0]],"max_card":8,"free_weight":18.0,"maxc_card":8,"maxc_weight":18.0}],"general_matchings":[{"name":"c3","n":3,"edges":[[0,1,1.884],[0,2,-1.739],[1,2,-0.593]],"max_card":1,"free_weight":1.884,"maxc_card":1,"maxc_weight":1.884,"min_edge_cover_len":2},{"name":"c5","n":5,"edges":[[0,1,11.183],[0,4,9.337],[1,2,0.38],[2,3,9.423],[3,4,3.735]],"max_card":2,"free_weight":20.606,"maxc_card":2,"maxc_weight":20.606,"min_edge_cover_len":3},{"name":"c7","n":7,"edges":[[0,1,10.444],[0,6,2.577],[1,2,-1.94],[2,3,7.743],[3,4,0.901],[4,5,11.363],[5,6,6.422]],"max_card":3,"free_weight":29.55,"maxc_card":3,"maxc_weight":29.55,"min_edge_cover_len":4},{"name":"petersen","n":10,"edges":[[0,1,-0.562],[0,4,-3.898],[0,5,7.095],[1,2,11.635],[1,6,11.232],[2,3,3.428],[2,7,3.191],[3,4,11.72],[3,8,10.229],[4,9,0.739],[5,7,9.514],[5,8,6.711],[6,8,1.152],[6,9,-0.111],[7,9,3.043]],"max_card":5,"free_weight":34.645,"maxc_card":5,"maxc_weight":34.645,"min_edge_cover_len":5},{"name":"k5","n":5,"edges":[[0,1,-2.505],[0,2,6.923],[0,3,-3.197],[0,4,5.67],[1,2,2.634],[1,3,-3.156],[1,4,8.797],[2,3,10.948],[2,4,-0.895],[3,4,8.289]],"max_card":2,"free_weight":19.745,"maxc_card":2,"maxc_weight":19.745,"min_edge_cover_len":3},{"name":"k6","n":6,"edges":[[0,1,-0.252],[0,2,10.892],[0,3,-1.942],[0,4,3.38],[0,5,3.107],[1,2,5.267],[1,3,0.755],[1,4,4.693],[1,5,9.915],[2,3,8.513],[2,4,-3.755],[2,5,11.152],[3,4,-3.729],[3,5,9.977],[4,5,4.049]],"max_card":3,"free_weight":25.561999999999998,"maxc_card":3,"maxc_weight":25.561999999999998,"min_edge_cover_len":3},{"name":"k7","n":7,"edges":[[0,1,9.043],[0,2,-2.919],[0,3,10.484],[0,4,-0.325],[0,5,-0.063],[0,6,9.824],[1,2,1.951],[1,3,7.354],[1,4,2.09],[1,5,7.956],[1,6,11.054],[2,3,-1.626],[2,4,0.472],[2,5,-2.02],[2,6,1.71],[3,4,-3.584],[3,5,6.356],[3,6,11.135],[4,5,0.814],[4,6,6.311],[5,6,11.101]],"max_card":3,"free_weight":24.751,"maxc_card":3,"maxc_weight":24.751,"min_edge_cover_len":4},{"name":"blossom_barbell","n":12,"edges":[[0,1,5.637],[0,2,8.706],[0,3,4.99],[0,4,-1.086],[1,2,-2.442],[1,3,7.632],[1,4,7.743],[2,3,-3.185],[2,4,8.794],[3,4,7.84],[4,5,8.519],[5,6,0.63],[6,7,9.96],[7,8,1.656],[7,9,1.863],[7,10,4.648],[7,11,3.972],[8,9,-0.577],[8,10,5.608],[8,11,10.978],[9,10,0.265],[9,11,2.284],[10,11,9.842]],"max_card":6,"free_weight":46.06,"maxc_card":6,"maxc_weight":46.06,"min_edge_cover_len":6},{"name":"flower_snark_j5","n":20,"edges":[[0,1,-0.247],[0,2,11.559],[0,3,3.344],[1,5,2.371],[1,17,5.363],[2,6,11.525],[2,19,3.419],[3,7,9.654],[3,18,11.83],[4,5,2.807],[4,6,8.825],[4,7,4.581],[5,9,0.49],[6,10,6.714],[7,11,0.201],[8,9,4.681],[8,10,-2.577],[8,11,6.306],[9,13,9.993],[10,14,7.457],[11,15,9.873],[12,13,1.18],[12,14,0.448],[12,15,-0.871],[13,17,-3.282],[14,18,11.044],[15,19,3.861],[16,17,-3.079],[16,18,5.224],[16,19,6.172]],"max_card":10,"free_weight":73.179,"maxc_card":10,"maxc_weight":69.047,"min_edge_cover_len":10},{"name":"nested_blossom","n":14,"edges":[[0,1,1.482],[0,2,-1.015],[0,5,7.322],[1,2,4.005],[1,12,11.782],[2,3,-1.096],[3,4,-2.573],[4,5,8.716],[4,6,-1.044],[5,8,10.456],[6,7,5.264],[7,8,9.206],[7,9,1.769],[8,11,-2.155],[9,10,3.519],[10,11,-0.117],[10,13,-0.956]],"max_card":7,"free_weight":33.223,"maxc_card":7,"maxc_weight":15.622,"min_edge_cover_len":7},{"name":"rand_gen_0","n":24,"edges":[[0,4,1.0],[0,6,12.0],[0,7,18.0],[0,9,10.0],[0,10,11.0],[0,11,20.0],[0,12,6.0],[0,13,2.0],[0,14,16.0],[0,16,16.0],[0,18,17.0],[0,19,16.0],[0,20,7.0],[0,22,14.0],[0,23,14.0],[1,3,12.0],[1,4,15.0],[1,5,9.0],[1,7,2.0],[1,9,1.0],[1,11,20.0],[1,12,6.0],[1,13,6.0],[1,14,18.0],[1,15,1.0],[1,17,14.0],[1,21,1.0],[1,22,20.0],[1,23,8.0],[2,3,19.0],[2,5,13.0],[2,7,12.0],[2,8,2.0],[2,9,15.0],[2,11,7.0],[2,12,16.0],[2,13,18.0],[2,14,13.0],[2,15,16.0],[2,16,4.0],[2,17,2.0],[2,18,6.0],[2,19,18.0],[2,20,18.0],[2,22,10.0],[2,23,18.0],[3,6,10.0],[3,8,7.0],[3,9,3.0],[3,11,13.0],[3,12,16.0],[3,14,1.0],[3,15,19.0],[3,17,12.0],[3,18,18.0],[3,19,9.0],[3,20,11.0],[3,21,12.0],[4,6,15.0],[4,9,4.0],[4,10,3.0],[4,11,2.0],[4,12,10.0],[4,13,16.0],[4,14,18.0],[4,16,19.0],[4,18,9.0],[4,19,14.0],[4,21,1.0],[4,22,5.0],[5,6,19.0],[5,7,8.0],[5,8,8.0],[5,9,16.0],[5,11,1.0],[5,14,13.0],[5,15,4.0],[5,16,9.0],[5,19,16.0],[5,21,14.0],[5,23,6.0],[6,7,9.0],[6,8,17.0],[6,9,11.0],[6,10,10.0],[6,12,19.0],[6,13,2.0],[6,14,6.0],[6,15,2.0],[6,17,14.0],[6,20,8.0],[6,21,3.0],[7,8,9.0],[7,9,4.0],[7,10,7.0],[7,11,7.0],[7,13,8.0],[7,17,9.0],[7,18,8.0],[7,21,5.0],[8,11,7.0],[8,12,1.0],[8,13,2.0],[8,16,14.0],[8,17,10.0],[8,18,2.0],[8,19,7.0],[8,20,7.0],[8,22,11.0],[9,10,17.0],[9,11,13.0],[9,16,2.0],[9,17,11.0],[9,18,14.0],[9,21,3.0],[10,12,8.0],[10,14,10.0],[10,16,17.0],[10,17,19.0],[10,18,7.0],[10,19,8.0],[10,20,9.0],[10,21,5.0],[10,22,11.0],[10,23,10.0],[11,16,18.0],[11,18,9.0],[11,20,1.0],[12,13,8.0],[12,15,5.0],[12,16,13.0],[12,18,10.0],[12,20,17.0],[12,21,1.0],[12,23,16.0],[13,14,3.0],[13,18,2.0],[14,16,6.0],[14,17,4.0],[14,19,13.0],[14,20,15.0],[15,16,9.0],[15,18,7.0],[15,20,2.0],[16,17,4.0],[16,20,6.0],[16,22,14.0],[17,18,10.0],[18,20,5.0],[18,21,11.0],[18,23,2.0],[21,23,6.0]],"max_card":12,"free_weight":204.0,"maxc_card":12,"maxc_weight":204.0,"min_edge_cover_len":12},{"name":"rand_gen_1","n":23,"edges":[[0,3,7.0],[0,4,3.0],[0,6,-12.0],[0,10,-5.0],[0,12,14.0],[0,14,11.0],[0,17,12.0],[0,18,-1.0],[1,5,-3.0],[1,9,-8.0],[1,12,-6.0],[1,19,8.0],[1,20,11.0],[1,22,-14.0],[2,5,7.0],[2,7,-9.0],[2,8,-10.0],[2,10,-11.0],[2,14,-3.0],[2,15,-11.0],[2,16,3.0],[2,18,10.0],[2,19,-7.0],[2,22,9.0],[3,12,-2.0],[3,14,3.0],[3,16,-2.0],[3,17,-4.0],[3,22,1.0],[4,5,2.0],[4,12,9.0],[5,16,13.0],[5,17,-4.0],[5,18,14.0],[5,21,1.0],[6,9,0.0],[6,12,-5.0],[6,13,-10.0],[6,14,-6.0],[7,9,11.0],[7,11,-7.0],[7,16,-10.0],[7,17,10.0],[7,18,6.0],[7,21,2.0],[7,22,8.0],[8,11,12.0],[8,19,-14.0],[8,20,-4.0],[8,21,-4.0],[9,18,-2.0],[9,19,-7.0],[9,21,4.0],[9,22,11.0],[10,12,-4.0],[10,20,13.0],[11,13,4.0],[11,15,12.0],[11,16,8.0],[11,17,7.0],[11,20,-7.0],[11,22,-1.0],[12,14,-9.0],[12,15,13.0],[12,17,-3.0],[12,18,-8.0],[12,21,9.0],[12,22,6.0],[13,18,-1.0],[13,22,2.0],[14,17,-7.0],[14,18,10.0],[14,21,1.0],[14,22,-12.0],[15,22,4.0],[16,17,15.0],[16,19,12.0],[16,21,2.0],[16,22,2.0],[17,19,2.0],[17,21,0.0],[19,21,6.0]],"max_card":11,"free_weight":106.0,"maxc_card":11,"maxc_weight":94.0,"min_edge_cover_len":12},{"name":"rand_gen_2","n":18,"edges":[[0,1,9.5884],[0,2,4.1755],[0,3,-1.704],[0,5,1.8653],[0,6,-2.89],[0,8,-7.0254],[0,9,-9.4945],[0,10,-9.6406],[0,12,-3.8219],[0,14,0.5318],[0,15,6.7812],[0,16,-5.4357],[0,17,-8.2413],[1,2,-2.5613],[1,3,-9.8572],[1,6,4.602],[1,7,7.52],[1,8,-5.7876],[1,9,7.3817],[1,10,-9.082],[1,11,5.2329],[1,13,-3.5479],[1,14,-6.5791],[1,15,5.0016],[1,17,-0.3733],[2,3,7.9852],[2,4,8.418],[2,6,-6.7934],[2,8,0.4276],[2,12,-2.5335],[2,14,-1.2732],[2,16,7.8826],[2,17,-8.2287],[3,4,-6.0594],[3,5,-8.8367],[3,7,-7.8833],[3,9,4.6959],[3,10,-9.3403],[3,11,6.3788],[3,13,-4.7527],[3,14,8.0811],[3,17,7.4278],[4,7,5.9474],[4,8,-7.8939],[4,9,-2.7915],[4,12,4.7354],[4,13,-9.3736],[4,14,-1.255],[4,15,6.1475],[4,16,-8.722],[4,17,-3.0563],[5,7,-7.0722],[5,8,6.6431],[5,9,5.9467],[5,12,5.0525],[5,14,3.4143],[5,16,8.5901],[5,17,9.8807],[6,7,-6.1551],[6,9,-0.9646],[6,11,-6.7492],[6,12,7.9026],[6,13,2.1717],[6,14,-9.2874],[6,15,-3.2503],[7,8,-2.137],[7,9,3.8762],[7,11,-8.0805],[7,13,-5.9313],[7,14,5.5545],[7,16,-2.1915],[7,17,4.2054],[8,9,2.1036],[8,12,-8.6099],[8,13,7.722],[8,14,6.7218],[8,15,-3.844],[8,16,-3.2052],[8,17,3.6765],[9,10,-3.2673],[9,11,-1.2941],[9,12,0.7247],[9,13,-5.5838],[9,14,3.7023],[9,15,-5.0562],[9,16,-1.5167],[9,17,-3.4013],[10,16,-9.1837],[10,17,7.1762],[11,12,-2.4675],[11,13,-3.4141],[11,15,7.4844],[11,16,4.0732],[11,17,6.1957],[12,13,5.2393],[12,17,5.3972],[13,15,-6.7072],[13,16,0.269],[13,17,4.0809],[14,15,-8.795],[14,17,9.8292],[15,16,-7.0459],[15,17,-8.8147],[16,17,-9.9026]],"max_card":9,"free_weight":68.839,"maxc_card":9,"maxc_weight":68.839,"min_edge_cover_len":9},{"name":"rand_gen_3","n":8,"edges":[[0,4,-3.0],[1,4,-3.0]],"max_card":1,"free_weight":0,"maxc_card":1,"maxc_weight":-3.0,"min_edge_cover_len":null},{"name":"rand_gen_4","n":18,"edges":[[0,5,-1.0],[0,14,-4.0],[0,15,-1.0],[1,4,-7.0],[3,11,-15.0],[3,17,-19.0],[4,8,-14.0],[4,17,-6.0],[5,6,-18.0],[5,9,-3.0],[5,11,-13.0],[5,12,-17.0],[5,13,-10.0],[6,12,-17.0],[8,11,-14.0],[8,14,-6.0],[11,12,-11.0],[12,13,-19.0],[13,17,-1.0],[14,16,-14.0]],"max_card":7,"free_weight":0,"maxc_card":7,"maxc_weight":-50.0,"min_edge_cover_len":null},{"name":"rand_gen_5","n":13,"edges":[[0,4,14.0],[1,10,11.0],[2,8,12.0],[3,10,20.0],[4,5,9.0],[4,7,17.0],[4,11,19.0],[5,6,15.0],[6,9,15.0],[8,9,20.0]],"max_card":4,"free_weight":74.0,"maxc_card":4,"maxc_weight":74.0,"min_edge_cover_len":null},{"name":"rand_gen_6","n":7,"edges":[[0,2,-11.0],[0,3,14.0],[0,6,6.0],[1,3,-3.0],[1,4,1.0],[1,5,-2.0],[1,6,-3.0],[2,4,-1.0],[2,5,8.0],[2,6,10.0],[3,6,-7.0],[4,5,10.0],[4,6,5.0],[5,6,5.0]],"max_card":3,"free_weight":34.0,"maxc_card":3,"maxc_weight":34.0,"min_edge_cover_len":4},{"name":"rand_gen_7","n":13,"edges":[[0,1,-3.1546],[0,2,4.9319],[0,4,-4.1821],[0,5,9.062],[0,7,6.3003],[0,8,-4.088],[0,12,-7.8857],[1,2,6.1503],[1,4,7.804],[1,5,9.9857],[1,6,-6.6876],[1,7,4.3253],[1,9,1.1462],[1,11,-9.0734],[1,12,-3.7863],[2,6,6.316],[2,10,-9.7333],[2,11,-1.4782],[2,12,-9.0184],[3,9,3.0975],[4,5,-7.5628],[4,10,5.0955],[5,6,0.1412],[5,7,-6.206],[5,8,-6.6664],[5,10,-3.4816],[5,12,3.978],[6,7,1.7329],[6,8,-1.1058],[6,10,-6.9452],[6,11,-3.5732],[6,12,3.7925],[7,10,-3.8049],[9,10,1.7841],[9,11,3.4396],[10,11,3.9038],[10,12,-1.1066],[11,12,-8.4404]],"max_card":6,"free_weight":31.3996,"maxc_card":6,"maxc_weight":31.3996,"min_edge_cover_len":7},{"name":"rand_gen_8","n":8,"edges":[[0,2,-1.0],[0,5,2.0],[0,6,1.0],[1,4,3.0],[1,6,-1.0],[2,4,0.0],[2,7,2.0],[3,5,3.0],[5,6,2.0],[6,7,3.0]],"max_card":4,"free_weight":9.0,"maxc_card":4,"maxc_weight":9.0,"min_edge_cover_len":4},{"name":"rand_gen_9","n":18,"edges":[[0,2,-8.0],[0,5,-8.0],[0,6,-18.0],[0,9,-19.0],[0,17,-3.0],[1,5,-9.0],[1,7,-8.0],[1,14,-3.0],[1,15,-6.0],[1,17,-4.0],[2,9,-5.0],[2,14,-15.0],[2,16,-12.0],[2,17,-19.0],[3,4,-4.0],[3,5,-7.0],[3,7,-5.0],[3,8,-17.0],[3,10,-7.0],[3,11,-3.0],[3,12,-9.0],[3,13,-8.0],[3,15,-6.0],[3,16,-15.0],[3,17,-12.0],[4,5,-18.0],[4,6,-2.0],[4,7,-15.0],[4,11,-16.0],[4,12,-7.0],[4,14,-13.0],[4,15,-2.0],[4,17,-2.0],[5,6,-4.0],[5,10,-9.0],[5,16,-17.0],[5,17,-3.0],[6,8,-12.0],[6,9,-6.0],[6,14,-14.0],[7,8,-20.0],[7,9,-19.0],[7,10,-9.0],[7,15,-6.0],[8,9,-6.0],[8,12,-19.0],[8,14,-4.0],[8,15,-19.0],[9,12,-17.0],[9,14,-2.0],[9,15,-15.0],[9,16,-4.0],[10,15,-12.0],[11,14,-7.0],[12,15,-7.0],[13,15,-5.0],[16,17,-12.0]],"max_card":9,"free_weight":0,"maxc_card":9,"maxc_weight":-48.0,"min_edge_cover_len":9},{"name":"rand_gen_10","n":20,"edges":[[0,4,16.0],[0,5,19.0],[0,8,1.0],[0,11,5.0],[0,13,1.0],[1,6,13.0],[1,11,7.0],[1,12,14.0],[1,13,16.0],[1,15,4.0],[1,17,10.0],[2,8,15.0],[2,9,2.0],[2,11,14.0],[2,12,3.0],[2,13,7.0],[3,15,8.0],[4,6,3.0],[4,9,5.0],[4,15,5.0],[4,17,19.0],[4,19,6.0],[5,11,11.0],[5,12,12.0],[6,8,1.0],[6,9,20.0],[6,12,2.0],[6,15,20.0],[6,18,18.0],[7,8,5.0],[7,16,17.0],[8,16,3.0],[9,11,1.0],[9,19,6.0],[10,13,2.0],[10,18,19.0],[11,12,9.0],[11,17,4.0],[12,13,16.0],[12,14,12.0],[16,19,4.0],[17,18,8.0],[17,19,7.0]],"max_card":10,"free_weight":145.0,"maxc_card":10,"maxc_weight":141.0,"min_edge_cover_len":10},{"name":"rand_gen_11","n":9,"edges":[[0,4,-5.0],[0,6,6.0],[1,2,4.0],[1,3,-14.0],[1,7,-9.0],[2,3,12.0],[2,6,-4.0],[2,7,-14.0],[3,4,-15.0],[3,6,-14.0],[4,6,-9.0],[5,6,-8.0],[5,7,-7.0],[5,8,14.0],[6,7,12.0]],"max_card":4,"free_weight":38.0,"maxc_card":4,"maxc_weight":33.0,"min_edge_cover_len":5},{"name":"rand_gen_12","n":12,"edges":[[0,1,-9.3396],[0,5,3.6168],[0,6,-2.654],[0,7,-3.1696],[0,9,7.6964],[0,10,-8.1104],[1,3,8.9391],[1,4,-1.1001],[1,5,-0.3673],[1,6,-6.5614],[1,7,5.9724],[1,8,3.8973],[1,9,-8.1217],[1,10,2.1754],[1,11,-5.5168],[2,6,-3.3874],[2,8,4.1393],[3,4,-1.235],[3,5,1.6977],[3,6,-8.7297],[3,7,-5.8502],[3,10,-7.5985],[4,5,-3.2126],[4,8,5.1571],[4,9,-0.142],[5,6,8.8392],[5,8,6.6272],[5,9,-0.0762],[5,10,-0.8876],[5,11,4.4113],[6,8,-6.6256],[6,9,0.5052],[6,10,6.6773],[6,11,6.0189],[7,8,6.3393],[7,9,8.0132],[7,10,-9.453],[7,11,0.2997],[8,9,-1.7698],[9,10,-3.4666],[9,11,-5.8431],[10,11,-8.7554]],"max_card":6,"free_weight":34.0634,"maxc_card":6,"maxc_weight":27.6617,"min_edge_cover_len":6},{"name":"rand_gen_13","n":10,"edges":[[0,8,3.0],[1,2,3.0],[1,5,-1.0],[1,7,2.0],[2,5,-1.0],[3,5,0.0],[3,6,-3.0],[4,7,2.0],[6,9,0.0]],"max_card":5,"free_weight":8.0,"maxc_card":5,"maxc_weight":8.0,"min_edge_cover_len":5},{"name":"rand_gen_14","n":19,"edges":[[0,1,-13.0],[0,2,-16.0],[0,5,-15.0],[0,6,-18.0],[0,13,-15.0],[0,14,-10.0],[0,15,-1.0],[0,16,-10.0],[1,2,-6.0],[1,3,-12.0],[1,6,-14.0],[1,7,-16.0],[1,8,-3.0],[1,10,-3.0],[1,18,-15.0],[2,4,-15.0],[2,5,-16.0],[2,6,-13.0],[2,7,-16.0],[2,8,-7.0],[2,9,-15.0],[2,14,-8.0],[2,15,-6.0],[2,16,-6.0],[2,18,-20.0],[3,5,-15.0],[3,7,-9.0],[3,8,-2.0],[3,11,-3.0],[3,13,-3.0],[3,14,-11.0],[3,15,-19.0],[3,17,-14.0],[3,18,-15.0],[4,5,-11.0],[4,9,-16.0],[4,10,-12.0],[4,11,-17.0],[4,12,-18.0],[4,14,-11.0],[4,16,-18.0],[4,17,-19.0],[4,18,-16.0],[5,6,-18.0],[5,8,-6.0],[5,11,-2.0],[5,13,-14.0],[5,14,-6.0],[5,15,-2.0],[5,16,-13.0],[5,17,-11.0],[6,7,-14.0],[6,8,-17.0],[6,10,-6.0],[6,11,-7.0],[6,12,-13.0],[6,14,-7.0],[6,15,-2.0],[6,16,-4.0],[7,10,-17.0],[7,12,-11.0],[7,13,-20.0],[7,14,-16.0],[7,15,-11.0],[7,16,-17.0],[7,17,-3.0],[7,18,-4.0],[8,10,-19.0],[8,11,-12.0],[8,14,-8.0],[9,11,-3.0],[9,12,-1.0],[9,14,-15.0],[9,16,-11.0],[9,17,-5.0],[10,12,-14.0],[10,14,-14.0],[10,15,-10.0],[10,18,-7.0],[11,12,-14.0],[11,14,-20.0],[11,15,-2.0],[11,16,-2.0],[11,18,-6.0],[12,15,-2.0],[12,16,-6.0],[13,14,-15.0],[13,16,-8.0],[13,17,-7.0],[13,18,-15.0],[14,16,-9.0],[14,17,-8.0],[15,16,-17.0],[15,17,-6.0],[16,18,-3.0],[17,18,-3.0]],"max_card":9,"free_weight":0,"maxc_card":9,"maxc_weight":-30.0,"min_edge_cover_len":10},{"name":"rand_gen_15","n":21,"edges":[[0,2,14.0],[0,13,14.0],[0,15,7.0],[0,16,18.0],[1,4,5.0],[1,16,2.0],[1,20,7.0],[2,4,5.0],[2,5,17.0],[2,14,11.0],[3,18,9.0],[4,6,15.0],[4,14,3.0],[5,13,9.0],[5,17,3.0],[5,18,13.0],[6,11,4.0],[6,16,2.0],[7,11,1.0],[8,9,2.0],[8,10,9.0],[8,19,18.0],[9,20,11.0],[10,14,13.0],[10,16,1.0],[10,20,18.0],[11,13,16.0],[12,17,4.0],[12,20,10.0],[13,18,19.0],[15,20,19.0],[16,18,9.0]],"max_card":10,"free_weight":129.0,"maxc_card":10,"maxc_weight":112.0,"min_edge_cover_len":11},{"name":"rand_gen_16","n":11,"edges":[[0,1,2.0],[0,5,-9.0],[0,9,8.0],[1,4,10.0],[1,9,-9.0],[2,4,-4.0],[2,5,-14.0],[3,6,10.0],[3,8,10.0],[3,10,-6.0],[4,5,5.0],[4,6,8.0],[4,7,-6.0],[4,9,3.0],[5,6,-12.0],[5,7,-5.0],[5,9,-3.0],[5,10,-5.0],[6,9,-1.0],[7,8,-13.0],[8,9,3.0],[9,10,1.0]],"max_card":5,"free_weight":28.0,"maxc_card":5,"maxc_weight":16.0,"min_edge_cover_len":6},{"name":"rand_gen_17","n":9,"edges":[[0,6,-7.8322],[1,5,5.7319],[1,7,-9.1314],[3,7,9.0359],[4,7,7.5267]],"max_card":3,"free_weight":14.767800000000001,"maxc_card":3,"maxc_weight":6.9356,"min_edge_cover_len":null},{"name":"rand_gen_18","n":7,"edges":[[1,5,2.0],[2,3,2.0],[3,5,-1.0],[4,5,2.0]],"max_card":2,"free_weight":4.0,"maxc_card":2,"maxc_weight":4.0,"min_edge_cover_len":null},{"name":"rand_gen_19","n":14,"edges":[[0,2,-17.0],[0,3,-20.0],[0,6,-14.0],[0,7,-7.0],[0,8,-3.0],[0,9,-17.0],[0,13,-9.0],[1,2,-14.0],[1,3,-14.0],[1,4,-10.0],[1,6,-6.0],[1,8,-12.0],[1,9,-14.0],[1,12,-5.0],[2,3,-9.0],[2,4,-18.0],[2,5,-6.0],[2,6,-8.0],[2,7,-10.0],[2,9,-10.0],[2,10,-18.0],[2,11,-8.0],[2,12,-1.0],[2,13,-14.0],[3,4,-1.0],[3,5,-10.0],[3,6,-15.0],[3,7,-3.0],[3,8,-3.0],[3,9,-11.0],[3,11,-11.0],[3,13,-9.0],[4,5,-8.0],[4,8,-7.0],[4,9,-11.0],[4,12,-1.0],[4,13,-6.0],[5,6,-20.0],[5,7,-16.0],[5,9,-5.0],[5,10,-2.0],[5,13,-4.0],[6,7,-20.0],[6,8,-2.0],[6,10,-14.0],[6,11,-20.0],[6,13,-14.0],[7,8,-8.0],[7,10,-3.0],[8,10,-3.0],[8,11,-3.0],[8,12,-20.0],[8,13,-11.0],[9,10,-10.0],[10,13,-11.0],[11,12,-14.0],[12,13,-16.0]],"max_card":7,"free_weight":0,"maxc_card":7,"maxc_weight":-28.0,"min_edge_cover_len":7}]}"#;

#[derive(Deserialize)]
struct MatchingBundle {
    bipartite_matchings: Vec<BipCase>,
    general_matchings: Vec<GenCase>,
}

#[derive(Deserialize)]
struct BipCase {
    name: String,
    n: u32,
    edges: Vec<(u32, u32, f64)>,
    max_card: usize,
    free_weight: f64,
    maxc_card: usize,
    maxc_weight: f64,
}

#[derive(Deserialize)]
struct GenCase {
    name: String,
    n: u32,
    edges: Vec<(u32, u32, f64)>,
    max_card: usize,
    free_weight: f64,
    maxc_card: usize,
    maxc_weight: f64,
    min_edge_cover_len: Option<usize>,
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
    fn gen_range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize % (hi - lo))
    }
}

fn brute_force_best_matching(
    n: usize,
    edges: &[(u32, u32, f64)],
    max_cardinality: bool,
) -> (usize, f64) {
    fn rec(
        idx: usize,
        used: u32,
        card: usize,
        weight: f64,
        edges: &[(u32, u32, f64)],
        max_card_mode: bool,
        best: &mut (usize, f64),
    ) {
        if idx == edges.len() {
            if max_card_mode {
                if card > best.0 || (card == best.0 && weight > best.1) {
                    *best = (card, weight);
                }
            } else if weight > best.1 {
                *best = (card, weight);
            }
            return;
        }
        // Option 1: skip edge
        rec(idx + 1, used, card, weight, edges, max_card_mode, best);
        // Option 2: take edge if endpoints free
        let (u, v, w) = edges[idx];
        let mask = (1u32 << u) | (1u32 << v);
        if used & mask == 0 {
            rec(
                idx + 1,
                used | mask,
                card + 1,
                weight + w,
                edges,
                max_card_mode,
                best,
            );
        }
    }
    assert!(n <= 12);
    let mut best = (
        0usize,
        if max_cardinality {
            f64::NEG_INFINITY
        } else {
            0.0
        },
    );
    if max_cardinality && edges.is_empty() {
        return (0, 0.0);
    }
    rec(0, 0, 0, 0.0, edges, max_cardinality, &mut best);
    if best.0 == 0 && !best.1.is_finite() {
        best.1 = 0.0;
    }
    best
}

#[test]
fn nx35_bipartite_matchings_parity() {
    let bundle: MatchingBundle = serde_json::from_str(NX35_MATCHING_FIXTURES).unwrap();
    for case in &bundle.bipartite_matchings {
        let net =
            Network::from_parts(vec![(); case.n as usize], case.edges.iter().copied()).unwrap();
        assert!(is_bipartite(&net), "{}: expected bipartite", case.name);
        let coloring = bipartite_coloring(&net).unwrap();
        assert_eq!(coloring.len(), case.n as usize);
        for &(u, v, _) in &case.edges {
            assert_ne!(coloring[u as usize], coloring[v as usize]);
        }

        // Hopcroft-Karp
        let hk = bipartite_maximum_matching(&net).unwrap();
        assert!(hk.is_valid(&net));
        assert!(hk.is_maximal(&net));
        assert_eq!(hk.len(), case.max_card, "{}: hopcroft-karp len", case.name);

        // General Edmonds cardinality agrees on bipartite
        let ed = maximum_cardinality_matching(&net);
        assert!(ed.is_valid(&net));
        assert_eq!(ed.len(), case.max_card, "{}: edmonds len", case.name);

        // Weighted bipartite (max_cardinality = false)
        let (bm_free, bw_free) = bipartite_max_weight_matching(&net, |&w| w, false).unwrap();
        let (gm_free, gw_free) = max_weight_matching(&net, |&w| w, false).unwrap();
        assert!(bm_free.is_valid(&net));
        assert!(gm_free.is_valid(&net));
        assert!(
            (bw_free - case.free_weight).abs() <= 1e-8,
            "{}: bip free {} != nx {}",
            case.name,
            bw_free,
            case.free_weight
        );
        assert!(
            (gw_free - case.free_weight).abs() <= 1e-8,
            "{}: gen free {} != nx {}",
            case.name,
            gw_free,
            case.free_weight
        );
        assert!((bm_free.weight_by(&net, |&w| w).unwrap() - bw_free).abs() <= 1e-9);

        // Weighted bipartite (max_cardinality = true)
        let (bm_mc, bw_mc) = bipartite_max_weight_matching(&net, |&w| w, true).unwrap();
        let (gm_mc, gw_mc) = max_weight_matching(&net, |&w| w, true).unwrap();
        assert!(bm_mc.is_valid(&net));
        assert!(gm_mc.is_valid(&net));
        assert_eq!(bm_mc.len(), case.maxc_card, "{}: bip maxc card", case.name);
        assert_eq!(gm_mc.len(), case.maxc_card, "{}: gen maxc card", case.name);
        assert!(
            (bw_mc - case.maxc_weight).abs() <= 1e-8,
            "{}: bip maxc {} != nx {}",
            case.name,
            bw_mc,
            case.maxc_weight
        );
        assert!(
            (gw_mc - case.maxc_weight).abs() <= 1e-8,
            "{}: gen maxc {} != nx {}",
            case.name,
            gw_mc,
            case.maxc_weight
        );
    }
}

#[test]
fn nx35_general_matchings_parity() {
    let bundle: MatchingBundle = serde_json::from_str(NX35_MATCHING_FIXTURES).unwrap();
    for case in &bundle.general_matchings {
        let net =
            Network::from_parts(vec![(); case.n as usize], case.edges.iter().copied()).unwrap();

        // Edmonds maximum cardinality
        let m_card = maximum_cardinality_matching(&net);
        assert!(m_card.is_valid(&net));
        assert!(m_card.is_maximal(&net));
        assert_eq!(
            m_card.len(),
            case.max_card,
            "{}: max_card mismatch",
            case.name
        );

        // Edmonds / Galil maximum weight (max_cardinality = false)
        let (m_free, w_free) = max_weight_matching(&net, |&w| w, false).unwrap();
        assert!(m_free.is_valid(&net));
        assert!(
            (w_free - case.free_weight).abs() <= 1e-7,
            "{}: free weight {} != nx {}",
            case.name,
            w_free,
            case.free_weight
        );
        assert!((m_free.weight_by(&net, |&w| w).unwrap() - w_free).abs() <= 1e-9);

        // Edmonds / Galil maximum weight (max_cardinality = true)
        let (m_mc, w_mc) = max_weight_matching(&net, |&w| w, true).unwrap();
        assert!(m_mc.is_valid(&net));
        assert_eq!(
            m_mc.len(),
            case.maxc_card,
            "{}: maxc card mismatch",
            case.name
        );
        assert!(
            (w_mc - case.maxc_weight).abs() <= 1e-7,
            "{}: maxc weight {} != nx {}",
            case.name,
            w_mc,
            case.maxc_weight
        );

        // Greedy 1/2-approximation bound
        let (m_greedy, w_greedy) = greedy_weighted_matching(&net, |&w| w).unwrap();
        assert!(m_greedy.is_valid(&net));
        assert!(w_greedy <= w_free + 1e-7);
        assert!(
            w_greedy >= 0.5 * w_free - 1e-7,
            "{}: greedy {} < 0.5 * opt {}",
            case.name,
            w_greedy,
            w_free
        );

        // Minimum edge cover (Gallai theorem + NX parity)
        let ec = min_edge_cover(&net);
        assert_eq!(
            ec.as_ref().map(Vec::len),
            case.min_edge_cover_len,
            "{}: min_edge_cover len mismatch",
            case.name
        );
        if let Some(cover) = ec {
            assert_eq!(cover.len(), case.n as usize - case.max_card);
            assert!(cover.windows(2).all(|w| w[0] < w[1]));
            let mut covered = vec![false; case.n as usize];
            for &(u, v) in &cover {
                assert!(u < v);
                assert!(
                    net.neighbors(u)
                        .unwrap()
                        .binary_search_by_key(&v, |x| x.node)
                        .is_ok()
                );
                covered[u as usize] = true;
                covered[v as usize] = true;
            }
            assert!(covered.into_iter().all(|c| c));
        }
    }
}

#[test]
fn edge_cases_and_errors() {
    // Empty and trivial graphs
    let g0 = Network::from_edges(0, []).unwrap();
    assert!(is_bipartite(&g0));
    assert_eq!(bipartite_coloring(&g0), Some(vec![]));
    let m0 = maximum_cardinality_matching(&g0);
    assert!(m0.is_empty());
    assert!(m0.is_valid(&g0));
    assert!(m0.is_maximal(&g0));
    assert!(m0.is_perfect(&g0));
    assert_eq!(min_edge_cover(&g0), Some(vec![]));

    let g1 = Network::from_edges(1, []).unwrap();
    assert!(is_bipartite(&g1));
    assert_eq!(bipartite_coloring(&g1), Some(vec![false]));
    let m1 = bipartite_maximum_matching(&g1).unwrap();
    assert!(m1.is_empty());
    assert!(!m1.is_perfect(&g1));
    assert_eq!(min_edge_cover(&g1), None);

    // Non-bipartite error
    let tri = Network::from_parts(vec![(); 3], [(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0)]).unwrap();
    assert!(!is_bipartite(&tri));
    assert_eq!(bipartite_coloring(&tri), None);
    assert_eq!(
        bipartite_maximum_matching(&tri),
        Err(MatchingError::NotBipartite)
    );
    assert_eq!(
        bipartite_max_weight_matching(&tri, |&w| w, false),
        Err(MatchingError::NotBipartite)
    );

    // Invalid weights (NaN, inf, -inf)
    let bad = Network::from_parts(vec![(); 2], [(0, 1, f64::NAN)]).unwrap();
    assert_eq!(
        bipartite_max_weight_matching(&bad, |&w| w, false),
        Err(MatchingError::InvalidWeight)
    );
    assert_eq!(
        max_weight_matching(&bad, |&w| w, false),
        Err(MatchingError::InvalidWeight)
    );
    assert_eq!(
        greedy_weighted_matching(&bad, |&w| w),
        Err(MatchingError::InvalidWeight)
    );

    let bad_inf = Network::from_parts(vec![(); 2], [(0, 1, f64::INFINITY)]).unwrap();
    assert_eq!(
        max_weight_matching(&bad_inf, |&w| w, true),
        Err(MatchingError::InvalidWeight)
    );

    // All-negative weights
    let neg_path =
        Network::from_parts(vec![(); 4], [(0, 1, -10.0), (1, 2, -1.0), (2, 3, -10.0)]).unwrap();
    let (m_free, w_free) = bipartite_max_weight_matching(&neg_path, |&w| w, false).unwrap();
    assert!(m_free.is_empty());
    assert_eq!(w_free, 0.0);
    let (m_mc, w_mc) = bipartite_max_weight_matching(&neg_path, |&w| w, true).unwrap();
    assert_eq!(m_mc.pairs, vec![(0, 1), (2, 3)]);
    assert_eq!(w_mc, -20.0);
    let (gm_mc, gw_mc) = max_weight_matching(&neg_path, |&w| w, true).unwrap();
    assert_eq!(gm_mc.pairs, vec![(0, 1), (2, 3)]);
    assert_eq!(gw_mc, -20.0);

    // Precision test for lexicographic duals: tiny weight difference next to huge weight
    let prec = Network::from_parts(
        vec![(); 4],
        [(0, 2, 1e-6), (0, 3, 2e-6), (1, 2, 1e9), (1, 3, 1e9)],
    )
    .unwrap();
    let (pm, pw) = bipartite_max_weight_matching(&prec, |&w| w, true).unwrap();
    assert!(pm.is_perfect(&prec));
    assert_eq!(pm.pairs, vec![(0, 3), (1, 2)]);
    assert!((pw - (1e9 + 2e-6)).abs() <= 1e-12);

    // Matching validation helpers on invalid / non-maximal matchings
    let p4 = Network::from_edges(4, [(0, 1), (1, 2), (2, 3)]).unwrap();
    let non_max = Matching {
        pairs: vec![(0, 1)],
        mate: vec![Some(1), Some(0), None, None],
    };
    assert!(non_max.is_valid(&p4));
    assert!(!non_max.is_maximal(&p4));
    assert!(!non_max.is_perfect(&p4));

    let fake_edge = Matching {
        pairs: vec![(0, 3)],
        mate: vec![Some(3), None, None, Some(0)],
    };
    assert!(!fake_edge.is_valid(&p4));
    assert!(!fake_edge.is_maximal(&p4));
    assert!(!fake_edge.is_perfect(&p4));
}

#[test]
fn randomized_fuzz_general_bipartite_and_bruteforce() {
    let mut rng = SplitMix64(0xDEAD_BEEF_9876_5432);

    // 60 small graphs (n <= 9) verified against exhaustive brute-force over ALL matchings!
    for trial in 0..60 {
        let n = rng.gen_range(3, 10);
        let p = 0.25 + 0.4 * rng.next_f64();
        let mut edges = Vec::new();
        for u in 0..n {
            for v in (u + 1)..n {
                if rng.next_f64() < p {
                    let w = match trial % 3 {
                        0 => rng.gen_range(0, 21) as f64 - 10.0,
                        1 => ((rng.next_f64() * 20.0 - 10.0) * 100.0).round() / 100.0,
                        _ => (rng.gen_range(0, 5) as f64) - 2.0,
                    };
                    edges.push((u as u32, v as u32, w));
                }
            }
        }
        let net = Network::from_parts(vec![(); n], edges.iter().copied()).unwrap();

        let (bf_free_c, bf_free_w) = brute_force_best_matching(n, &edges, false);
        let (bf_mc_c, bf_mc_w) = brute_force_best_matching(n, &edges, true);
        let _ = bf_free_c;

        let ed = maximum_cardinality_matching(&net);
        assert!(ed.is_valid(&net));
        assert_eq!(
            ed.len(),
            bf_mc_c,
            "trial {trial}: edmonds card vs bruteforce"
        );

        let (m_free, w_free) = max_weight_matching(&net, |&w| w, false).unwrap();
        assert!(m_free.is_valid(&net));
        assert!(
            (w_free - bf_free_w).abs() <= 1e-8,
            "trial {trial}: free {w_free} vs bruteforce {bf_free_w}"
        );

        let (m_mc, w_mc) = max_weight_matching(&net, |&w| w, true).unwrap();
        assert!(m_mc.is_valid(&net));
        assert_eq!(
            m_mc.len(),
            bf_mc_c,
            "trial {trial}: maxc card vs bruteforce"
        );
        assert!(
            (w_mc - bf_mc_w).abs() <= 1e-8,
            "trial {trial}: maxc {w_mc} vs bruteforce {bf_mc_w}"
        );

        if is_bipartite(&net) {
            let (bm_free, bw_free) = bipartite_max_weight_matching(&net, |&w| w, false).unwrap();
            let (bm_mc, bw_mc) = bipartite_max_weight_matching(&net, |&w| w, true).unwrap();
            assert!(bm_free.is_valid(&net));
            assert!(bm_mc.is_valid(&net));
            assert!((bw_free - bf_free_w).abs() <= 1e-8);
            assert_eq!(bm_mc.len(), bf_mc_c);
            assert!((bw_mc - bf_mc_w).abs() <= 1e-8);
        }
    }

    // 80 larger random general graphs: Edmonds cardinality == Galil unit-weight max_cardinality
    for trial in 0..80 {
        let n = rng.gen_range(10, 32);
        let p = 0.15 + 0.35 * rng.next_f64();
        let mut edges = Vec::new();
        for u in 0..n {
            for v in (u + 1)..n {
                if rng.next_f64() < p {
                    let w = ((rng.next_f64() * 30.0 - 10.0) * 100.0).round() / 100.0;
                    edges.push((u as u32, v as u32, w));
                }
            }
        }
        let net = Network::from_parts(vec![(); n], edges).unwrap();
        let ed = maximum_cardinality_matching(&net);
        let (galil_unit, _) = max_weight_matching(&net, |_| 1.0, true).unwrap();
        assert!(ed.is_valid(&net));
        assert!(galil_unit.is_valid(&net));
        assert_eq!(
            ed.len(),
            galil_unit.len(),
            "trial {trial}: edmonds {} vs galil unit {}",
            ed.len(),
            galil_unit.len()
        );
        let (opt_m, opt_w) = max_weight_matching(&net, |&w| w, false).unwrap();
        let (gr_m, gr_w) = greedy_weighted_matching(&net, |&w| w).unwrap();
        assert!(opt_m.is_valid(&net));
        assert!(gr_m.is_valid(&net));
        assert!(gr_w >= 0.5 * opt_w - 1e-7 && gr_w <= opt_w + 1e-7);
    }

    // 60 random bipartite graphs: Hopcroft-Karp == Edmonds & Hungarian == Galil
    for trial in 0..60 {
        let nl = rng.gen_range(4, 18);
        let nr = rng.gen_range(4, 18);
        let n = nl + nr;
        let p = 0.2 + 0.45 * rng.next_f64();
        let mut edges = Vec::new();
        for l in 0..nl {
            for r in nl..n {
                if rng.next_f64() < p {
                    let w = ((rng.next_f64() * 20.0 - 8.0) * 100.0).round() / 100.0;
                    edges.push((l as u32, r as u32, w));
                }
            }
        }
        let net = Network::from_parts(vec![(); n], edges).unwrap();
        let hk = bipartite_maximum_matching(&net).unwrap();
        let ed = maximum_cardinality_matching(&net);
        assert_eq!(hk.len(), ed.len(), "bip trial {trial}");

        for max_card in [false, true] {
            let (bm, bw) = bipartite_max_weight_matching(&net, |&w| w, max_card).unwrap();
            let (gm, gw) = max_weight_matching(&net, |&w| w, max_card).unwrap();
            assert!(bm.is_valid(&net));
            assert!(gm.is_valid(&net));
            if max_card {
                assert_eq!(bm.len(), hk.len());
                assert_eq!(gm.len(), hk.len());
            }
            assert!(
                (bw - gw).abs() <= 1e-7,
                "bip trial {trial} max_card={max_card}: hungarian {bw} vs galil {gw}"
            );
        }
    }
}

#[test]
fn hopcroft_karp_deep_path_no_stack_overflow() {
    let n = 50_000u32;
    let net = Network::from_edges(n, (0..n - 1).map(|i| (i, i + 1))).unwrap();
    let m = bipartite_maximum_matching(&net).unwrap();
    assert_eq!(m.len(), (n / 2) as usize);
    assert!(m.is_perfect(&net));
}

#[test]
fn determinism_across_repeated_runs() {
    let edges = [
        (0, 1, 3.5),
        (1, 2, 2.0),
        (2, 0, 4.0),
        (2, 3, 1.5),
        (3, 4, 5.0),
        (4, 5, 2.5),
        (5, 0, 3.0),
    ];
    let net = Network::from_parts(vec![(); 6], edges).unwrap();
    assert_eq!(
        maximum_cardinality_matching(&net),
        maximum_cardinality_matching(&net)
    );
    assert_eq!(
        max_weight_matching(&net, |&w| w, false),
        max_weight_matching(&net, |&w| w, false)
    );
    assert_eq!(
        max_weight_matching(&net, |&w| w, true),
        max_weight_matching(&net, |&w| w, true)
    );
    assert_eq!(
        greedy_weighted_matching(&net, |&w| w),
        greedy_weighted_matching(&net, |&w| w)
    );
    assert_eq!(min_edge_cover(&net), min_edge_cover(&net));
}

#[test]
#[ignore]
fn bench_realistic_scale_matchings() {
    use std::time::Instant;
    let mut rng = SplitMix64(99);

    // 1. Hopcroft-Karp on 20,000-node, ~80,000-edge bipartite graph
    let mut edges_hk = Vec::new();
    for l in 0..10_000u32 {
        for _ in 0..8 {
            let r = 10_000 + rng.gen_range(0, 10_000) as u32;
            edges_hk.push((l, r));
        }
    }
    edges_hk.sort_unstable();
    edges_hk.dedup();
    let net_hk = Network::from_edges(20_000, edges_hk).unwrap();
    let t0 = Instant::now();
    let m_hk = bipartite_maximum_matching(&net_hk).unwrap();
    println!(
        "hopcroft_karp (n=20000, m={}): |M|={} in {:?}",
        net_hk.edge_count(),
        m_hk.len(),
        t0.elapsed()
    );

    // 2. Sparse Hungarian on 1,000-node, ~5,000-edge weighted bipartite graph
    let mut edges_hb = Vec::new();
    for l in 0..500u32 {
        for _ in 0..10 {
            let r = 500 + rng.gen_range(0, 500) as u32;
            edges_hb.push((l, r, (rng.next_f64() * 100.0 - 10.0)));
        }
    }
    edges_hb.sort_by_key(|&(u, v, _)| (u, v));
    edges_hb.dedup_by_key(|e| (e.0, e.1));
    let net_hb = Network::from_parts(vec![(); 1000], edges_hb).unwrap();
    let t0 = Instant::now();
    let (m_hb, w_hb) = bipartite_max_weight_matching(&net_hb, |&w| w, true).unwrap();
    println!(
        "bipartite_max_weight (n=1000, m={}): |M|={}, w={:.2} in {:?}",
        net_hb.edge_count(),
        m_hb.len(),
        w_hb,
        t0.elapsed()
    );

    // 3. Edmonds Blossom cardinality on 2,000-node, ~8,000-edge general graph
    let mut edges_ed = Vec::new();
    for u in 0..2000u32 {
        for _ in 0..4 {
            let v = rng.gen_range(0, 2000) as u32;
            if u != v {
                let (a, b) = if u < v { (u, v) } else { (v, u) };
                edges_ed.push((a, b));
            }
        }
    }
    edges_ed.sort_unstable();
    edges_ed.dedup();
    let net_ed = Network::from_edges(2000, edges_ed).unwrap();
    let t0 = Instant::now();
    let m_ed = maximum_cardinality_matching(&net_ed);
    println!(
        "edmonds_blossom (n=2000, m={}): |M|={} in {:?}",
        net_ed.edge_count(),
        m_ed.len(),
        t0.elapsed()
    );

    // 4. Galil Weighted Blossom on 300-node, ~1,500-edge general graph
    let mut edges_gw = Vec::new();
    for u in 0..300u32 {
        for _ in 0..5 {
            let v = rng.gen_range(0, 300) as u32;
            if u != v {
                let (a, b) = if u < v { (u, v) } else { (v, u) };
                edges_gw.push((a, b, rng.next_f64() * 50.0));
            }
        }
    }
    edges_gw.sort_by_key(|&(u, v, _)| (u, v));
    edges_gw.dedup_by_key(|e| (e.0, e.1));
    let net_gw = Network::from_parts(vec![(); 300], edges_gw).unwrap();
    let t0 = Instant::now();
    let (m_gw, w_gw) = max_weight_matching(&net_gw, |&w| w, false).unwrap();
    println!(
        "galil_weighted_blossom (n=300, m={}): |M|={}, w={:.2} in {:?}",
        net_gw.edge_count(),
        m_gw.len(),
        w_gw,
        t0.elapsed()
    );
}

// ============================================================================
// Audit Regression Tests (LOW-1: Large Integer Weights >= 2^52 in Blossom)
// ============================================================================

/// Exact `O(n * 2^n)` bitmask DP oracle in `i128` for small graphs (`n <= 14`).
/// Returns `(free_opt_weight, max_card, max_card_opt_weight)`.
fn exact_matching_oracle_i128(n: usize, adj_w: &[Vec<Option<i128>>]) -> (i128, usize, i128) {
    let states = 1usize << n;
    let mut dp_free = vec![0i128; states];
    let mut dp_card: Vec<(usize, i128)> = vec![(0, 0); states];

    for mask in 1..states {
        let u = mask.trailing_zeros() as usize;
        let without_u = mask ^ (1 << u);

        // Option 1: leave vertex u unmatched.
        let mut best_free = dp_free[without_u];
        let mut best_card = dp_card[without_u];

        // Option 2: match u with some higher vertex v in mask.
        let mut rem = without_u;
        while rem != 0 {
            let v = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            if let Some(w) = adj_w[u][v] {
                let sub = without_u ^ (1 << v);
                let cand_free = dp_free[sub] + w;
                if cand_free > best_free {
                    best_free = cand_free;
                }
                let (sc, sw) = dp_card[sub];
                let cand_card = (sc + 1, sw + w);
                if cand_card.0 > best_card.0
                    || (cand_card.0 == best_card.0 && cand_card.1 > best_card.1)
                {
                    best_card = cand_card;
                }
            }
        }

        dp_free[mask] = best_free;
        dp_card[mask] = best_card;
    }

    let full = states - 1;
    (dp_free[full], dp_card[full].0, dp_card[full].1)
}

#[test]
fn max_weight_matching_exact_for_large_integer_weights_at_and_above_2_pow_52() {
    // Reproduces LOW-1 (adv_bigw.py): weights 2^52 + {0..7} and 2^53 + {0..7}
    // previously produced suboptimal matchings when slacks were evaluated in f64.
    let mut rng = SplitMix64(0xB105_50AA_2026_0052);

    for &base_exp in &[52u32, 53u32, 60u32] {
        let base: u64 = 1u64 << base_exp;
        for trial in 0..100 {
            let n = rng.gen_range(4, 15);
            let mut edges_f64 = Vec::new();
            let mut adj_w = vec![vec![None; n]; n];
            for u in 0..n {
                for v in (u + 1)..n {
                    if rng.next_f64() < 0.45 {
                        let offset = rng.next_u64() % 8;
                        let w_f64 = (base + offset) as f64;
                        let w_exact = w_f64 as i128;
                        edges_f64.push((u as u32, v as u32, w_f64));
                        adj_w[u][v] = Some(w_exact);
                        adj_w[v][u] = Some(w_exact);
                    }
                }
            }

            let net = Network::from_parts(vec![(); n], edges_f64).unwrap();
            let (want_free, want_card, want_maxc) = exact_matching_oracle_i128(n, &adj_w);

            let (m_free, _) = max_weight_matching(&net, |&w| w, false).unwrap();
            let got_free: i128 = m_free
                .pairs
                .iter()
                .map(|&(u, v)| adj_w[u as usize][v as usize].unwrap())
                .sum();
            assert_eq!(
                got_free, want_free,
                "base 2^{base_exp} trial {trial} (free): got={got_free} != opt={want_free}"
            );

            let (m_maxc, _) = max_weight_matching(&net, |&w| w, true).unwrap();
            assert_eq!(
                m_maxc.len(),
                want_card,
                "base 2^{base_exp} trial {trial} (max_card): card {} != {want_card}",
                m_maxc.len()
            );
            let got_maxc: i128 = m_maxc
                .pairs
                .iter()
                .map(|&(u, v)| adj_w[u as usize][v as usize].unwrap())
                .sum();
            assert_eq!(
                got_maxc, want_maxc,
                "base 2^{base_exp} trial {trial} (max_card): got={got_maxc} != opt={want_maxc}"
            );
        }
    }
}
