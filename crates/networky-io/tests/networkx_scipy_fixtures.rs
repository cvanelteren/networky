//! Self-contained NetworkX 3.5 & SciPy 1.16 fixture interoperability tests.
//!
//! Fixtures below were generated directly by NetworkX 3.5 and `scipy.io.mmwrite`.

use networky_io::{
    AttrValue, Format, read_adjlist_str, read_edgelist_str, read_gexf_str, read_gml_str,
    read_graphml_str, read_json_nodelink_str, read_mtx_str, read_pajek_str, read_str,
    write_string,
};

const KARATE_NODES: usize = 34;
const KARATE_EDGES: usize = 78;
const KARATE_WEIGHT_SUM: f64 = 231.0;

const KARATE_GRAPHML: &str = r###"<graphml xmlns="http://graphml.graphdrawing.org/xmlns" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <key id="d2" for="edge" attr.name="weight" attr.type="long" />
  <key id="d1" for="node" attr.name="club" attr.type="string" />
  <key id="d0" for="graph" attr.name="name" attr.type="string" />
  <graph edgedefault="undirected">
    <node id="0">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="1">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="2">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="3">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="4">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="5">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="6">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="7">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="8">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="9">
      <data key="d1">Officer</data>
    </node>
    <node id="10">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="11">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="12">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="13">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="14">
      <data key="d1">Officer</data>
    </node>
    <node id="15">
      <data key="d1">Officer</data>
    </node>
    <node id="16">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="17">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="18">
      <data key="d1">Officer</data>
    </node>
    <node id="19">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="20">
      <data key="d1">Officer</data>
    </node>
    <node id="21">
      <data key="d1">Mr. Hi</data>
    </node>
    <node id="22">
      <data key="d1">Officer</data>
    </node>
    <node id="23">
      <data key="d1">Officer</data>
    </node>
    <node id="24">
      <data key="d1">Officer</data>
    </node>
    <node id="25">
      <data key="d1">Officer</data>
    </node>
    <node id="26">
      <data key="d1">Officer</data>
    </node>
    <node id="27">
      <data key="d1">Officer</data>
    </node>
    <node id="28">
      <data key="d1">Officer</data>
    </node>
    <node id="29">
      <data key="d1">Officer</data>
    </node>
    <node id="30">
      <data key="d1">Officer</data>
    </node>
    <node id="31">
      <data key="d1">Officer</data>
    </node>
    <node id="32">
      <data key="d1">Officer</data>
    </node>
    <node id="33">
      <data key="d1">Officer</data>
    </node>
    <edge source="0" target="1">
      <data key="d2">4</data>
    </edge>
    <edge source="0" target="2">
      <data key="d2">5</data>
    </edge>
    <edge source="0" target="3">
      <data key="d2">3</data>
    </edge>
    <edge source="0" target="4">
      <data key="d2">3</data>
    </edge>
    <edge source="0" target="5">
      <data key="d2">3</data>
    </edge>
    <edge source="0" target="6">
      <data key="d2">3</data>
    </edge>
    <edge source="0" target="7">
      <data key="d2">2</data>
    </edge>
    <edge source="0" target="8">
      <data key="d2">2</data>
    </edge>
    <edge source="0" target="10">
      <data key="d2">2</data>
    </edge>
    <edge source="0" target="11">
      <data key="d2">3</data>
    </edge>
    <edge source="0" target="12">
      <data key="d2">1</data>
    </edge>
    <edge source="0" target="13">
      <data key="d2">3</data>
    </edge>
    <edge source="0" target="17">
      <data key="d2">2</data>
    </edge>
    <edge source="0" target="19">
      <data key="d2">2</data>
    </edge>
    <edge source="0" target="21">
      <data key="d2">2</data>
    </edge>
    <edge source="0" target="31">
      <data key="d2">2</data>
    </edge>
    <edge source="1" target="2">
      <data key="d2">6</data>
    </edge>
    <edge source="1" target="3">
      <data key="d2">3</data>
    </edge>
    <edge source="1" target="7">
      <data key="d2">4</data>
    </edge>
    <edge source="1" target="13">
      <data key="d2">5</data>
    </edge>
    <edge source="1" target="17">
      <data key="d2">1</data>
    </edge>
    <edge source="1" target="19">
      <data key="d2">2</data>
    </edge>
    <edge source="1" target="21">
      <data key="d2">2</data>
    </edge>
    <edge source="1" target="30">
      <data key="d2">2</data>
    </edge>
    <edge source="2" target="3">
      <data key="d2">3</data>
    </edge>
    <edge source="2" target="7">
      <data key="d2">4</data>
    </edge>
    <edge source="2" target="8">
      <data key="d2">5</data>
    </edge>
    <edge source="2" target="9">
      <data key="d2">1</data>
    </edge>
    <edge source="2" target="13">
      <data key="d2">3</data>
    </edge>
    <edge source="2" target="27">
      <data key="d2">2</data>
    </edge>
    <edge source="2" target="28">
      <data key="d2">2</data>
    </edge>
    <edge source="2" target="32">
      <data key="d2">2</data>
    </edge>
    <edge source="3" target="7">
      <data key="d2">3</data>
    </edge>
    <edge source="3" target="12">
      <data key="d2">3</data>
    </edge>
    <edge source="3" target="13">
      <data key="d2">3</data>
    </edge>
    <edge source="4" target="6">
      <data key="d2">2</data>
    </edge>
    <edge source="4" target="10">
      <data key="d2">3</data>
    </edge>
    <edge source="5" target="6">
      <data key="d2">5</data>
    </edge>
    <edge source="5" target="10">
      <data key="d2">3</data>
    </edge>
    <edge source="5" target="16">
      <data key="d2">3</data>
    </edge>
    <edge source="6" target="16">
      <data key="d2">3</data>
    </edge>
    <edge source="8" target="30">
      <data key="d2">3</data>
    </edge>
    <edge source="8" target="32">
      <data key="d2">3</data>
    </edge>
    <edge source="8" target="33">
      <data key="d2">4</data>
    </edge>
    <edge source="9" target="33">
      <data key="d2">2</data>
    </edge>
    <edge source="13" target="33">
      <data key="d2">3</data>
    </edge>
    <edge source="14" target="32">
      <data key="d2">3</data>
    </edge>
    <edge source="14" target="33">
      <data key="d2">2</data>
    </edge>
    <edge source="15" target="32">
      <data key="d2">3</data>
    </edge>
    <edge source="15" target="33">
      <data key="d2">4</data>
    </edge>
    <edge source="18" target="32">
      <data key="d2">1</data>
    </edge>
    <edge source="18" target="33">
      <data key="d2">2</data>
    </edge>
    <edge source="19" target="33">
      <data key="d2">1</data>
    </edge>
    <edge source="20" target="32">
      <data key="d2">3</data>
    </edge>
    <edge source="20" target="33">
      <data key="d2">1</data>
    </edge>
    <edge source="22" target="32">
      <data key="d2">2</data>
    </edge>
    <edge source="22" target="33">
      <data key="d2">3</data>
    </edge>
    <edge source="23" target="25">
      <data key="d2">5</data>
    </edge>
    <edge source="23" target="27">
      <data key="d2">4</data>
    </edge>
    <edge source="23" target="29">
      <data key="d2">3</data>
    </edge>
    <edge source="23" target="32">
      <data key="d2">5</data>
    </edge>
    <edge source="23" target="33">
      <data key="d2">4</data>
    </edge>
    <edge source="24" target="25">
      <data key="d2">2</data>
    </edge>
    <edge source="24" target="27">
      <data key="d2">3</data>
    </edge>
    <edge source="24" target="31">
      <data key="d2">2</data>
    </edge>
    <edge source="25" target="31">
      <data key="d2">7</data>
    </edge>
    <edge source="26" target="29">
      <data key="d2">4</data>
    </edge>
    <edge source="26" target="33">
      <data key="d2">2</data>
    </edge>
    <edge source="27" target="33">
      <data key="d2">4</data>
    </edge>
    <edge source="28" target="31">
      <data key="d2">2</data>
    </edge>
    <edge source="28" target="33">
      <data key="d2">2</data>
    </edge>
    <edge source="29" target="32">
      <data key="d2">4</data>
    </edge>
    <edge source="29" target="33">
      <data key="d2">2</data>
    </edge>
    <edge source="30" target="32">
      <data key="d2">3</data>
    </edge>
    <edge source="30" target="33">
      <data key="d2">3</data>
    </edge>
    <edge source="31" target="32">
      <data key="d2">4</data>
    </edge>
    <edge source="31" target="33">
      <data key="d2">4</data>
    </edge>
    <edge source="32" target="33">
      <data key="d2">5</data>
    </edge>
    <data key="d0">Zachary's Karate Club</data>
  </graph>
</graphml>"###;
const KARATE_GEXF: &str = r###"<gexf xmlns="http://www.gexf.net/1.2draft" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.gexf.net/1.2draft http://www.gexf.net/1.2draft/gexf.xsd" version="1.2">
  <meta lastmodifieddate="2026-12-19">
    <creator>NetworkX 3.5</creator>
  </meta>
  <graph defaultedgetype="undirected" mode="static" name="Zachary's Karate Club">
    <attributes mode="static" class="node">
      <attribute id="0" title="club" type="string" />
    </attributes>
    <nodes>
      <node id="0" label="0">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="1" label="1">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="2" label="2">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="3" label="3">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="4" label="4">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="5" label="5">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="6" label="6">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="7" label="7">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="8" label="8">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="9" label="9">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="10" label="10">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="11" label="11">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="12" label="12">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="13" label="13">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="14" label="14">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="15" label="15">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="16" label="16">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="17" label="17">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="18" label="18">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="19" label="19">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="20" label="20">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="21" label="21">
        <attvalues>
          <attvalue for="0" value="Mr. Hi" />
        </attvalues>
      </node>
      <node id="22" label="22">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="23" label="23">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="24" label="24">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="25" label="25">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="26" label="26">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="27" label="27">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="28" label="28">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="29" label="29">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="30" label="30">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="31" label="31">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="32" label="32">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
      <node id="33" label="33">
        <attvalues>
          <attvalue for="0" value="Officer" />
        </attvalues>
      </node>
    </nodes>
    <edges>
      <edge source="0" target="1" id="0" weight="4" />
      <edge source="0" target="2" id="1" weight="5" />
      <edge source="0" target="3" id="2" weight="3" />
      <edge source="0" target="4" id="3" weight="3" />
      <edge source="0" target="5" id="4" weight="3" />
      <edge source="0" target="6" id="5" weight="3" />
      <edge source="0" target="7" id="6" weight="2" />
      <edge source="0" target="8" id="7" weight="2" />
      <edge source="0" target="10" id="8" weight="2" />
      <edge source="0" target="11" id="9" weight="3" />
      <edge source="0" target="12" id="10" weight="1" />
      <edge source="0" target="13" id="11" weight="3" />
      <edge source="0" target="17" id="12" weight="2" />
      <edge source="0" target="19" id="13" weight="2" />
      <edge source="0" target="21" id="14" weight="2" />
      <edge source="0" target="31" id="15" weight="2" />
      <edge source="1" target="2" id="16" weight="6" />
      <edge source="1" target="3" id="17" weight="3" />
      <edge source="1" target="7" id="18" weight="4" />
      <edge source="1" target="13" id="19" weight="5" />
      <edge source="1" target="17" id="20" weight="1" />
      <edge source="1" target="19" id="21" weight="2" />
      <edge source="1" target="21" id="22" weight="2" />
      <edge source="1" target="30" id="23" weight="2" />
      <edge source="2" target="3" id="24" weight="3" />
      <edge source="2" target="7" id="25" weight="4" />
      <edge source="2" target="8" id="26" weight="5" />
      <edge source="2" target="9" id="27" weight="1" />
      <edge source="2" target="13" id="28" weight="3" />
      <edge source="2" target="27" id="29" weight="2" />
      <edge source="2" target="28" id="30" weight="2" />
      <edge source="2" target="32" id="31" weight="2" />
      <edge source="3" target="7" id="32" weight="3" />
      <edge source="3" target="12" id="33" weight="3" />
      <edge source="3" target="13" id="34" weight="3" />
      <edge source="4" target="6" id="35" weight="2" />
      <edge source="4" target="10" id="36" weight="3" />
      <edge source="5" target="6" id="37" weight="5" />
      <edge source="5" target="10" id="38" weight="3" />
      <edge source="5" target="16" id="39" weight="3" />
      <edge source="6" target="16" id="40" weight="3" />
      <edge source="8" target="30" id="41" weight="3" />
      <edge source="8" target="32" id="42" weight="3" />
      <edge source="8" target="33" id="43" weight="4" />
      <edge source="9" target="33" id="44" weight="2" />
      <edge source="13" target="33" id="45" weight="3" />
      <edge source="14" target="32" id="46" weight="3" />
      <edge source="14" target="33" id="47" weight="2" />
      <edge source="15" target="32" id="48" weight="3" />
      <edge source="15" target="33" id="49" weight="4" />
      <edge source="18" target="32" id="50" weight="1" />
      <edge source="18" target="33" id="51" weight="2" />
      <edge source="19" target="33" id="52" weight="1" />
      <edge source="20" target="32" id="53" weight="3" />
      <edge source="20" target="33" id="54" weight="1" />
      <edge source="22" target="32" id="55" weight="2" />
      <edge source="22" target="33" id="56" weight="3" />
      <edge source="23" target="25" id="57" weight="5" />
      <edge source="23" target="27" id="58" weight="4" />
      <edge source="23" target="29" id="59" weight="3" />
      <edge source="23" target="32" id="60" weight="5" />
      <edge source="23" target="33" id="61" weight="4" />
      <edge source="24" target="25" id="62" weight="2" />
      <edge source="24" target="27" id="63" weight="3" />
      <edge source="24" target="31" id="64" weight="2" />
      <edge source="25" target="31" id="65" weight="7" />
      <edge source="26" target="29" id="66" weight="4" />
      <edge source="26" target="33" id="67" weight="2" />
      <edge source="27" target="33" id="68" weight="4" />
      <edge source="28" target="31" id="69" weight="2" />
      <edge source="28" target="33" id="70" weight="2" />
      <edge source="29" target="32" id="71" weight="4" />
      <edge source="29" target="33" id="72" weight="2" />
      <edge source="30" target="32" id="73" weight="3" />
      <edge source="30" target="33" id="74" weight="3" />
      <edge source="31" target="32" id="75" weight="4" />
      <edge source="31" target="33" id="76" weight="4" />
      <edge source="32" target="33" id="77" weight="5" />
    </edges>
  </graph>
</gexf>"###;
const KARATE_GML: &str = r###"graph [
  name "Zachary's Karate Club"
  node [
    id 0
    label "0"
    club "Mr. Hi"
  ]
  node [
    id 1
    label "1"
    club "Mr. Hi"
  ]
  node [
    id 2
    label "2"
    club "Mr. Hi"
  ]
  node [
    id 3
    label "3"
    club "Mr. Hi"
  ]
  node [
    id 4
    label "4"
    club "Mr. Hi"
  ]
  node [
    id 5
    label "5"
    club "Mr. Hi"
  ]
  node [
    id 6
    label "6"
    club "Mr. Hi"
  ]
  node [
    id 7
    label "7"
    club "Mr. Hi"
  ]
  node [
    id 8
    label "8"
    club "Mr. Hi"
  ]
  node [
    id 9
    label "9"
    club "Officer"
  ]
  node [
    id 10
    label "10"
    club "Mr. Hi"
  ]
  node [
    id 11
    label "11"
    club "Mr. Hi"
  ]
  node [
    id 12
    label "12"
    club "Mr. Hi"
  ]
  node [
    id 13
    label "13"
    club "Mr. Hi"
  ]
  node [
    id 14
    label "14"
    club "Officer"
  ]
  node [
    id 15
    label "15"
    club "Officer"
  ]
  node [
    id 16
    label "16"
    club "Mr. Hi"
  ]
  node [
    id 17
    label "17"
    club "Mr. Hi"
  ]
  node [
    id 18
    label "18"
    club "Officer"
  ]
  node [
    id 19
    label "19"
    club "Mr. Hi"
  ]
  node [
    id 20
    label "20"
    club "Officer"
  ]
  node [
    id 21
    label "21"
    club "Mr. Hi"
  ]
  node [
    id 22
    label "22"
    club "Officer"
  ]
  node [
    id 23
    label "23"
    club "Officer"
  ]
  node [
    id 24
    label "24"
    club "Officer"
  ]
  node [
    id 25
    label "25"
    club "Officer"
  ]
  node [
    id 26
    label "26"
    club "Officer"
  ]
  node [
    id 27
    label "27"
    club "Officer"
  ]
  node [
    id 28
    label "28"
    club "Officer"
  ]
  node [
    id 29
    label "29"
    club "Officer"
  ]
  node [
    id 30
    label "30"
    club "Officer"
  ]
  node [
    id 31
    label "31"
    club "Officer"
  ]
  node [
    id 32
    label "32"
    club "Officer"
  ]
  node [
    id 33
    label "33"
    club "Officer"
  ]
  edge [
    source 0
    target 1
    weight 4
  ]
  edge [
    source 0
    target 2
    weight 5
  ]
  edge [
    source 0
    target 3
    weight 3
  ]
  edge [
    source 0
    target 4
    weight 3
  ]
  edge [
    source 0
    target 5
    weight 3
  ]
  edge [
    source 0
    target 6
    weight 3
  ]
  edge [
    source 0
    target 7
    weight 2
  ]
  edge [
    source 0
    target 8
    weight 2
  ]
  edge [
    source 0
    target 10
    weight 2
  ]
  edge [
    source 0
    target 11
    weight 3
  ]
  edge [
    source 0
    target 12
    weight 1
  ]
  edge [
    source 0
    target 13
    weight 3
  ]
  edge [
    source 0
    target 17
    weight 2
  ]
  edge [
    source 0
    target 19
    weight 2
  ]
  edge [
    source 0
    target 21
    weight 2
  ]
  edge [
    source 0
    target 31
    weight 2
  ]
  edge [
    source 1
    target 2
    weight 6
  ]
  edge [
    source 1
    target 3
    weight 3
  ]
  edge [
    source 1
    target 7
    weight 4
  ]
  edge [
    source 1
    target 13
    weight 5
  ]
  edge [
    source 1
    target 17
    weight 1
  ]
  edge [
    source 1
    target 19
    weight 2
  ]
  edge [
    source 1
    target 21
    weight 2
  ]
  edge [
    source 1
    target 30
    weight 2
  ]
  edge [
    source 2
    target 3
    weight 3
  ]
  edge [
    source 2
    target 7
    weight 4
  ]
  edge [
    source 2
    target 8
    weight 5
  ]
  edge [
    source 2
    target 9
    weight 1
  ]
  edge [
    source 2
    target 13
    weight 3
  ]
  edge [
    source 2
    target 27
    weight 2
  ]
  edge [
    source 2
    target 28
    weight 2
  ]
  edge [
    source 2
    target 32
    weight 2
  ]
  edge [
    source 3
    target 7
    weight 3
  ]
  edge [
    source 3
    target 12
    weight 3
  ]
  edge [
    source 3
    target 13
    weight 3
  ]
  edge [
    source 4
    target 6
    weight 2
  ]
  edge [
    source 4
    target 10
    weight 3
  ]
  edge [
    source 5
    target 6
    weight 5
  ]
  edge [
    source 5
    target 10
    weight 3
  ]
  edge [
    source 5
    target 16
    weight 3
  ]
  edge [
    source 6
    target 16
    weight 3
  ]
  edge [
    source 8
    target 30
    weight 3
  ]
  edge [
    source 8
    target 32
    weight 3
  ]
  edge [
    source 8
    target 33
    weight 4
  ]
  edge [
    source 9
    target 33
    weight 2
  ]
  edge [
    source 13
    target 33
    weight 3
  ]
  edge [
    source 14
    target 32
    weight 3
  ]
  edge [
    source 14
    target 33
    weight 2
  ]
  edge [
    source 15
    target 32
    weight 3
  ]
  edge [
    source 15
    target 33
    weight 4
  ]
  edge [
    source 18
    target 32
    weight 1
  ]
  edge [
    source 18
    target 33
    weight 2
  ]
  edge [
    source 19
    target 33
    weight 1
  ]
  edge [
    source 20
    target 32
    weight 3
  ]
  edge [
    source 20
    target 33
    weight 1
  ]
  edge [
    source 22
    target 32
    weight 2
  ]
  edge [
    source 22
    target 33
    weight 3
  ]
  edge [
    source 23
    target 25
    weight 5
  ]
  edge [
    source 23
    target 27
    weight 4
  ]
  edge [
    source 23
    target 29
    weight 3
  ]
  edge [
    source 23
    target 32
    weight 5
  ]
  edge [
    source 23
    target 33
    weight 4
  ]
  edge [
    source 24
    target 25
    weight 2
  ]
  edge [
    source 24
    target 27
    weight 3
  ]
  edge [
    source 24
    target 31
    weight 2
  ]
  edge [
    source 25
    target 31
    weight 7
  ]
  edge [
    source 26
    target 29
    weight 4
  ]
  edge [
    source 26
    target 33
    weight 2
  ]
  edge [
    source 27
    target 33
    weight 4
  ]
  edge [
    source 28
    target 31
    weight 2
  ]
  edge [
    source 28
    target 33
    weight 2
  ]
  edge [
    source 29
    target 32
    weight 4
  ]
  edge [
    source 29
    target 33
    weight 2
  ]
  edge [
    source 30
    target 32
    weight 3
  ]
  edge [
    source 30
    target 33
    weight 3
  ]
  edge [
    source 31
    target 32
    weight 4
  ]
  edge [
    source 31
    target 33
    weight 4
  ]
  edge [
    source 32
    target 33
    weight 5
  ]
]"###;
const KARATE_PAJEK: &str = r###"*vertices 34
1 0 0.0 0.0 ellipse club "Mr. Hi"
2 1 0.0 0.0 ellipse club "Mr. Hi"
3 2 0.0 0.0 ellipse club "Mr. Hi"
4 3 0.0 0.0 ellipse club "Mr. Hi"
5 4 0.0 0.0 ellipse club "Mr. Hi"
6 5 0.0 0.0 ellipse club "Mr. Hi"
7 6 0.0 0.0 ellipse club "Mr. Hi"
8 7 0.0 0.0 ellipse club "Mr. Hi"
9 8 0.0 0.0 ellipse club "Mr. Hi"
10 9 0.0 0.0 ellipse club Officer
11 10 0.0 0.0 ellipse club "Mr. Hi"
12 11 0.0 0.0 ellipse club "Mr. Hi"
13 12 0.0 0.0 ellipse club "Mr. Hi"
14 13 0.0 0.0 ellipse club "Mr. Hi"
15 14 0.0 0.0 ellipse club Officer
16 15 0.0 0.0 ellipse club Officer
17 16 0.0 0.0 ellipse club "Mr. Hi"
18 17 0.0 0.0 ellipse club "Mr. Hi"
19 18 0.0 0.0 ellipse club Officer
20 19 0.0 0.0 ellipse club "Mr. Hi"
21 20 0.0 0.0 ellipse club Officer
22 21 0.0 0.0 ellipse club "Mr. Hi"
23 22 0.0 0.0 ellipse club Officer
24 23 0.0 0.0 ellipse club Officer
25 24 0.0 0.0 ellipse club Officer
26 25 0.0 0.0 ellipse club Officer
27 26 0.0 0.0 ellipse club Officer
28 27 0.0 0.0 ellipse club Officer
29 28 0.0 0.0 ellipse club Officer
30 29 0.0 0.0 ellipse club Officer
31 30 0.0 0.0 ellipse club Officer
32 31 0.0 0.0 ellipse club Officer
33 32 0.0 0.0 ellipse club Officer
34 33 0.0 0.0 ellipse club Officer
*edges
1 2 4
1 3 5
1 4 3
1 5 3
1 6 3
1 7 3
1 8 2
1 9 2
1 11 2
1 12 3
1 13 1
1 14 3
1 18 2
1 20 2
1 22 2
1 32 2
2 3 6
2 4 3
2 8 4
2 14 5
2 18 1
2 20 2
2 22 2
2 31 2
3 4 3
3 8 4
3 9 5
3 10 1
3 14 3
3 28 2
3 29 2
3 33 2
4 8 3
4 13 3
4 14 3
5 7 2
5 11 3
6 7 5
6 11 3
6 17 3
7 17 3
9 31 3
9 33 3
9 34 4
10 34 2
14 34 3
15 33 3
15 34 2
16 33 3
16 34 4
19 33 1
19 34 2
20 34 1
21 33 3
21 34 1
23 33 2
23 34 3
24 26 5
24 28 4
24 30 3
24 33 5
24 34 4
25 26 2
25 28 3
25 32 2
26 32 7
27 30 4
27 34 2
28 34 4
29 32 2
29 34 2
30 33 4
30 34 2
31 33 3
31 34 3
32 33 4
32 34 4
33 34 5"###;
const KARATE_ADJLIST: &str = r###"0 1 2 3 4 5 6 7 8 10 11 12 13 17 19 21 31
1 2 3 7 13 17 19 21 30
2 3 7 8 9 13 27 28 32
3 7 12 13
4 6 10
5 6 10 16
6 16
7
8 30 32 33
9 33
10
11
12
13 33
14 32 33
15 32 33
16
17
18 32 33
19 33
20 32 33
21
22 32 33
23 25 27 29 32 33
24 25 27 31
25 31
26 29 33
27 33
28 31 33
29 32 33
30 32 33
31 32 33
32 33
33"###;
const KARATE_EDGELIST: &str = r###"0 1 4
0 2 5
0 3 3
0 4 3
0 5 3
0 6 3
0 7 2
0 8 2
0 10 2
0 11 3
0 12 1
0 13 3
0 17 2
0 19 2
0 21 2
0 31 2
1 2 6
1 3 3
1 7 4
1 13 5
1 17 1
1 19 2
1 21 2
1 30 2
2 3 3
2 7 4
2 8 5
2 9 1
2 13 3
2 27 2
2 28 2
2 32 2
3 7 3
3 12 3
3 13 3
4 6 2
4 10 3
5 6 5
5 10 3
5 16 3
6 16 3
8 30 3
8 32 3
8 33 4
9 33 2
13 33 3
14 32 3
14 33 2
15 32 3
15 33 4
18 32 1
18 33 2
19 33 1
20 32 3
20 33 1
22 32 2
22 33 3
23 25 5
23 27 4
23 29 3
23 32 5
23 33 4
24 25 2
24 27 3
24 31 2
25 31 7
26 29 4
26 33 2
27 33 4
28 31 2
28 33 2
29 32 4
29 33 2
30 32 3
30 33 3
31 32 4
31 33 4
32 33 5"###;
const KARATE_JSON_LINKS: &str = r###"{
  "directed": false,
  "multigraph": false,
  "graph": {
    "name": "Zachary's Karate Club"
  },
  "nodes": [
    {
      "club": "Mr. Hi",
      "id": "0"
    },
    {
      "club": "Mr. Hi",
      "id": "1"
    },
    {
      "club": "Mr. Hi",
      "id": "2"
    },
    {
      "club": "Mr. Hi",
      "id": "3"
    },
    {
      "club": "Mr. Hi",
      "id": "4"
    },
    {
      "club": "Mr. Hi",
      "id": "5"
    },
    {
      "club": "Mr. Hi",
      "id": "6"
    },
    {
      "club": "Mr. Hi",
      "id": "7"
    },
    {
      "club": "Mr. Hi",
      "id": "8"
    },
    {
      "club": "Officer",
      "id": "9"
    },
    {
      "club": "Mr. Hi",
      "id": "10"
    },
    {
      "club": "Mr. Hi",
      "id": "11"
    },
    {
      "club": "Mr. Hi",
      "id": "12"
    },
    {
      "club": "Mr. Hi",
      "id": "13"
    },
    {
      "club": "Officer",
      "id": "14"
    },
    {
      "club": "Officer",
      "id": "15"
    },
    {
      "club": "Mr. Hi",
      "id": "16"
    },
    {
      "club": "Mr. Hi",
      "id": "17"
    },
    {
      "club": "Officer",
      "id": "18"
    },
    {
      "club": "Mr. Hi",
      "id": "19"
    },
    {
      "club": "Officer",
      "id": "20"
    },
    {
      "club": "Mr. Hi",
      "id": "21"
    },
    {
      "club": "Officer",
      "id": "22"
    },
    {
      "club": "Officer",
      "id": "23"
    },
    {
      "club": "Officer",
      "id": "24"
    },
    {
      "club": "Officer",
      "id": "25"
    },
    {
      "club": "Officer",
      "id": "26"
    },
    {
      "club": "Officer",
      "id": "27"
    },
    {
      "club": "Officer",
      "id": "28"
    },
    {
      "club": "Officer",
      "id": "29"
    },
    {
      "club": "Officer",
      "id": "30"
    },
    {
      "club": "Officer",
      "id": "31"
    },
    {
      "club": "Officer",
      "id": "32"
    },
    {
      "club": "Officer",
      "id": "33"
    }
  ],
  "links": [
    {
      "weight": 4,
      "source": "0",
      "target": "1"
    },
    {
      "weight": 5,
      "source": "0",
      "target": "2"
    },
    {
      "weight": 3,
      "source": "0",
      "target": "3"
    },
    {
      "weight": 3,
      "source": "0",
      "target": "4"
    },
    {
      "weight": 3,
      "source": "0",
      "target": "5"
    },
    {
      "weight": 3,
      "source": "0",
      "target": "6"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "7"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "8"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "10"
    },
    {
      "weight": 3,
      "source": "0",
      "target": "11"
    },
    {
      "weight": 1,
      "source": "0",
      "target": "12"
    },
    {
      "weight": 3,
      "source": "0",
      "target": "13"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "17"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "19"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "21"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "31"
    },
    {
      "weight": 6,
      "source": "1",
      "target": "2"
    },
    {
      "weight": 3,
      "source": "1",
      "target": "3"
    },
    {
      "weight": 4,
      "source": "1",
      "target": "7"
    },
    {
      "weight": 5,
      "source": "1",
      "target": "13"
    },
    {
      "weight": 1,
      "source": "1",
      "target": "17"
    },
    {
      "weight": 2,
      "source": "1",
      "target": "19"
    },
    {
      "weight": 2,
      "source": "1",
      "target": "21"
    },
    {
      "weight": 2,
      "source": "1",
      "target": "30"
    },
    {
      "weight": 3,
      "source": "2",
      "target": "3"
    },
    {
      "weight": 4,
      "source": "2",
      "target": "7"
    },
    {
      "weight": 5,
      "source": "2",
      "target": "8"
    },
    {
      "weight": 1,
      "source": "2",
      "target": "9"
    },
    {
      "weight": 3,
      "source": "2",
      "target": "13"
    },
    {
      "weight": 2,
      "source": "2",
      "target": "27"
    },
    {
      "weight": 2,
      "source": "2",
      "target": "28"
    },
    {
      "weight": 2,
      "source": "2",
      "target": "32"
    },
    {
      "weight": 3,
      "source": "3",
      "target": "7"
    },
    {
      "weight": 3,
      "source": "3",
      "target": "12"
    },
    {
      "weight": 3,
      "source": "3",
      "target": "13"
    },
    {
      "weight": 2,
      "source": "4",
      "target": "6"
    },
    {
      "weight": 3,
      "source": "4",
      "target": "10"
    },
    {
      "weight": 5,
      "source": "5",
      "target": "6"
    },
    {
      "weight": 3,
      "source": "5",
      "target": "10"
    },
    {
      "weight": 3,
      "source": "5",
      "target": "16"
    },
    {
      "weight": 3,
      "source": "6",
      "target": "16"
    },
    {
      "weight": 3,
      "source": "8",
      "target": "30"
    },
    {
      "weight": 3,
      "source": "8",
      "target": "32"
    },
    {
      "weight": 4,
      "source": "8",
      "target": "33"
    },
    {
      "weight": 2,
      "source": "9",
      "target": "33"
    },
    {
      "weight": 3,
      "source": "13",
      "target": "33"
    },
    {
      "weight": 3,
      "source": "14",
      "target": "32"
    },
    {
      "weight": 2,
      "source": "14",
      "target": "33"
    },
    {
      "weight": 3,
      "source": "15",
      "target": "32"
    },
    {
      "weight": 4,
      "source": "15",
      "target": "33"
    },
    {
      "weight": 1,
      "source": "18",
      "target": "32"
    },
    {
      "weight": 2,
      "source": "18",
      "target": "33"
    },
    {
      "weight": 1,
      "source": "19",
      "target": "33"
    },
    {
      "weight": 3,
      "source": "20",
      "target": "32"
    },
    {
      "weight": 1,
      "source": "20",
      "target": "33"
    },
    {
      "weight": 2,
      "source": "22",
      "target": "32"
    },
    {
      "weight": 3,
      "source": "22",
      "target": "33"
    },
    {
      "weight": 5,
      "source": "23",
      "target": "25"
    },
    {
      "weight": 4,
      "source": "23",
      "target": "27"
    },
    {
      "weight": 3,
      "source": "23",
      "target": "29"
    },
    {
      "weight": 5,
      "source": "23",
      "target": "32"
    },
    {
      "weight": 4,
      "source": "23",
      "target": "33"
    },
    {
      "weight": 2,
      "source": "24",
      "target": "25"
    },
    {
      "weight": 3,
      "source": "24",
      "target": "27"
    },
    {
      "weight": 2,
      "source": "24",
      "target": "31"
    },
    {
      "weight": 7,
      "source": "25",
      "target": "31"
    },
    {
      "weight": 4,
      "source": "26",
      "target": "29"
    },
    {
      "weight": 2,
      "source": "26",
      "target": "33"
    },
    {
      "weight": 4,
      "source": "27",
      "target": "33"
    },
    {
      "weight": 2,
      "source": "28",
      "target": "31"
    },
    {
      "weight": 2,
      "source": "28",
      "target": "33"
    },
    {
      "weight": 4,
      "source": "29",
      "target": "32"
    },
    {
      "weight": 2,
      "source": "29",
      "target": "33"
    },
    {
      "weight": 3,
      "source": "30",
      "target": "32"
    },
    {
      "weight": 3,
      "source": "30",
      "target": "33"
    },
    {
      "weight": 4,
      "source": "31",
      "target": "32"
    },
    {
      "weight": 4,
      "source": "31",
      "target": "33"
    },
    {
      "weight": 5,
      "source": "32",
      "target": "33"
    }
  ]
}"###;
const KARATE_JSON_EDGES: &str = r###"{
  "directed": false,
  "multigraph": false,
  "graph": {
    "name": "Zachary's Karate Club"
  },
  "nodes": [
    {
      "club": "Mr. Hi",
      "id": "0"
    },
    {
      "club": "Mr. Hi",
      "id": "1"
    },
    {
      "club": "Mr. Hi",
      "id": "2"
    },
    {
      "club": "Mr. Hi",
      "id": "3"
    },
    {
      "club": "Mr. Hi",
      "id": "4"
    },
    {
      "club": "Mr. Hi",
      "id": "5"
    },
    {
      "club": "Mr. Hi",
      "id": "6"
    },
    {
      "club": "Mr. Hi",
      "id": "7"
    },
    {
      "club": "Mr. Hi",
      "id": "8"
    },
    {
      "club": "Officer",
      "id": "9"
    },
    {
      "club": "Mr. Hi",
      "id": "10"
    },
    {
      "club": "Mr. Hi",
      "id": "11"
    },
    {
      "club": "Mr. Hi",
      "id": "12"
    },
    {
      "club": "Mr. Hi",
      "id": "13"
    },
    {
      "club": "Officer",
      "id": "14"
    },
    {
      "club": "Officer",
      "id": "15"
    },
    {
      "club": "Mr. Hi",
      "id": "16"
    },
    {
      "club": "Mr. Hi",
      "id": "17"
    },
    {
      "club": "Officer",
      "id": "18"
    },
    {
      "club": "Mr. Hi",
      "id": "19"
    },
    {
      "club": "Officer",
      "id": "20"
    },
    {
      "club": "Mr. Hi",
      "id": "21"
    },
    {
      "club": "Officer",
      "id": "22"
    },
    {
      "club": "Officer",
      "id": "23"
    },
    {
      "club": "Officer",
      "id": "24"
    },
    {
      "club": "Officer",
      "id": "25"
    },
    {
      "club": "Officer",
      "id": "26"
    },
    {
      "club": "Officer",
      "id": "27"
    },
    {
      "club": "Officer",
      "id": "28"
    },
    {
      "club": "Officer",
      "id": "29"
    },
    {
      "club": "Officer",
      "id": "30"
    },
    {
      "club": "Officer",
      "id": "31"
    },
    {
      "club": "Officer",
      "id": "32"
    },
    {
      "club": "Officer",
      "id": "33"
    }
  ],
  "edges": [
    {
      "weight": 4,
      "source": "0",
      "target": "1"
    },
    {
      "weight": 5,
      "source": "0",
      "target": "2"
    },
    {
      "weight": 3,
      "source": "0",
      "target": "3"
    },
    {
      "weight": 3,
      "source": "0",
      "target": "4"
    },
    {
      "weight": 3,
      "source": "0",
      "target": "5"
    },
    {
      "weight": 3,
      "source": "0",
      "target": "6"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "7"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "8"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "10"
    },
    {
      "weight": 3,
      "source": "0",
      "target": "11"
    },
    {
      "weight": 1,
      "source": "0",
      "target": "12"
    },
    {
      "weight": 3,
      "source": "0",
      "target": "13"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "17"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "19"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "21"
    },
    {
      "weight": 2,
      "source": "0",
      "target": "31"
    },
    {
      "weight": 6,
      "source": "1",
      "target": "2"
    },
    {
      "weight": 3,
      "source": "1",
      "target": "3"
    },
    {
      "weight": 4,
      "source": "1",
      "target": "7"
    },
    {
      "weight": 5,
      "source": "1",
      "target": "13"
    },
    {
      "weight": 1,
      "source": "1",
      "target": "17"
    },
    {
      "weight": 2,
      "source": "1",
      "target": "19"
    },
    {
      "weight": 2,
      "source": "1",
      "target": "21"
    },
    {
      "weight": 2,
      "source": "1",
      "target": "30"
    },
    {
      "weight": 3,
      "source": "2",
      "target": "3"
    },
    {
      "weight": 4,
      "source": "2",
      "target": "7"
    },
    {
      "weight": 5,
      "source": "2",
      "target": "8"
    },
    {
      "weight": 1,
      "source": "2",
      "target": "9"
    },
    {
      "weight": 3,
      "source": "2",
      "target": "13"
    },
    {
      "weight": 2,
      "source": "2",
      "target": "27"
    },
    {
      "weight": 2,
      "source": "2",
      "target": "28"
    },
    {
      "weight": 2,
      "source": "2",
      "target": "32"
    },
    {
      "weight": 3,
      "source": "3",
      "target": "7"
    },
    {
      "weight": 3,
      "source": "3",
      "target": "12"
    },
    {
      "weight": 3,
      "source": "3",
      "target": "13"
    },
    {
      "weight": 2,
      "source": "4",
      "target": "6"
    },
    {
      "weight": 3,
      "source": "4",
      "target": "10"
    },
    {
      "weight": 5,
      "source": "5",
      "target": "6"
    },
    {
      "weight": 3,
      "source": "5",
      "target": "10"
    },
    {
      "weight": 3,
      "source": "5",
      "target": "16"
    },
    {
      "weight": 3,
      "source": "6",
      "target": "16"
    },
    {
      "weight": 3,
      "source": "8",
      "target": "30"
    },
    {
      "weight": 3,
      "source": "8",
      "target": "32"
    },
    {
      "weight": 4,
      "source": "8",
      "target": "33"
    },
    {
      "weight": 2,
      "source": "9",
      "target": "33"
    },
    {
      "weight": 3,
      "source": "13",
      "target": "33"
    },
    {
      "weight": 3,
      "source": "14",
      "target": "32"
    },
    {
      "weight": 2,
      "source": "14",
      "target": "33"
    },
    {
      "weight": 3,
      "source": "15",
      "target": "32"
    },
    {
      "weight": 4,
      "source": "15",
      "target": "33"
    },
    {
      "weight": 1,
      "source": "18",
      "target": "32"
    },
    {
      "weight": 2,
      "source": "18",
      "target": "33"
    },
    {
      "weight": 1,
      "source": "19",
      "target": "33"
    },
    {
      "weight": 3,
      "source": "20",
      "target": "32"
    },
    {
      "weight": 1,
      "source": "20",
      "target": "33"
    },
    {
      "weight": 2,
      "source": "22",
      "target": "32"
    },
    {
      "weight": 3,
      "source": "22",
      "target": "33"
    },
    {
      "weight": 5,
      "source": "23",
      "target": "25"
    },
    {
      "weight": 4,
      "source": "23",
      "target": "27"
    },
    {
      "weight": 3,
      "source": "23",
      "target": "29"
    },
    {
      "weight": 5,
      "source": "23",
      "target": "32"
    },
    {
      "weight": 4,
      "source": "23",
      "target": "33"
    },
    {
      "weight": 2,
      "source": "24",
      "target": "25"
    },
    {
      "weight": 3,
      "source": "24",
      "target": "27"
    },
    {
      "weight": 2,
      "source": "24",
      "target": "31"
    },
    {
      "weight": 7,
      "source": "25",
      "target": "31"
    },
    {
      "weight": 4,
      "source": "26",
      "target": "29"
    },
    {
      "weight": 2,
      "source": "26",
      "target": "33"
    },
    {
      "weight": 4,
      "source": "27",
      "target": "33"
    },
    {
      "weight": 2,
      "source": "28",
      "target": "31"
    },
    {
      "weight": 2,
      "source": "28",
      "target": "33"
    },
    {
      "weight": 4,
      "source": "29",
      "target": "32"
    },
    {
      "weight": 2,
      "source": "29",
      "target": "33"
    },
    {
      "weight": 3,
      "source": "30",
      "target": "32"
    },
    {
      "weight": 3,
      "source": "30",
      "target": "33"
    },
    {
      "weight": 4,
      "source": "31",
      "target": "32"
    },
    {
      "weight": 4,
      "source": "31",
      "target": "33"
    },
    {
      "weight": 5,
      "source": "32",
      "target": "33"
    }
  ]
}"###;
const KARATE_MTX: &str = r###"%%MatrixMarket matrix coordinate real symmetric
%
34 34 78
2 1 4
3 1 5
4 1 3
5 1 3
6 1 3
7 1 3
8 1 2
9 1 2
11 1 2
12 1 3
13 1 1
14 1 3
18 1 2
20 1 2
22 1 2
32 1 2
3 2 6
4 2 3
8 2 4
14 2 5
18 2 1
20 2 2
22 2 2
31 2 2
4 3 3
8 3 4
9 3 5
10 3 1
14 3 3
28 3 2
29 3 2
33 3 2
8 4 3
13 4 3
14 4 3
7 5 2
11 5 3
7 6 5
11 6 3
17 6 3
17 7 3
31 9 3
33 9 3
34 9 4
34 10 2
34 14 3
33 15 3
34 15 2
33 16 3
34 16 4
33 19 1
34 19 2
34 20 1
33 21 3
34 21 1
33 23 2
34 23 3
26 24 5
28 24 4
30 24 3
33 24 5
34 24 4
26 25 2
28 25 3
32 25 2
32 26 7
30 27 4
34 27 2
34 28 4
32 29 2
34 29 2
33 30 4
34 30 2
33 31 3
34 31 3
33 32 4
34 32 4
34 33 5
"###;

const SPECIAL_GRAPHML: &str = r###"<graphml xmlns="http://graphml.graphdrawing.org/xmlns" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <key id="d7" for="edge" attr.name="hops" attr.type="long" />
  <key id="d6" for="edge" attr.name="kind" attr.type="string" />
  <key id="d5" for="edge" attr.name="weight" attr.type="double" />
  <key id="d4" for="node" attr.name="active" attr.type="boolean" />
  <key id="d3" for="node" attr.name="count" attr.type="long" />
  <key id="d2" for="node" attr.name="score" attr.type="double" />
  <key id="d1" for="node" attr.name="label" attr.type="string" />
  <key id="d0" for="graph" attr.name="name" attr.type="string" />
  <graph edgedefault="directed">
    <node id="a &amp; b">
      <data key="d1">Node &lt;1&gt;</data>
      <data key="d2">3.5</data>
      <data key="d3">7</data>
      <data key="d4">True</data>
    </node>
    <node id="c&quot;d">
      <data key="d1">Quote "Node"</data>
      <data key="d2">-1.25</data>
      <data key="d3">0</data>
      <data key="d4">False</data>
    </node>
    <node id="iso_node">
      <data key="d1">Isolated</data>
      <data key="d2">0.0</data>
      <data key="d3">1</data>
      <data key="d4">True</data>
    </node>
    <edge source="a &amp; b" target="c&quot;d">
      <data key="d5">2.5</data>
      <data key="d6">strong &amp; fast</data>
      <data key="d7">3</data>
    </edge>
    <data key="d0">test &amp; &lt;graph&gt; "quoted"</data>
  </graph>
</graphml>"###;
const SPECIAL_GEXF: &str = r###"<gexf xmlns="http://www.gexf.net/1.2draft" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.gexf.net/1.2draft http://www.gexf.net/1.2draft/gexf.xsd" version="1.2">
  <meta lastmodifieddate="2026-12-19">
    <creator>NetworkX 3.5</creator>
  </meta>
  <graph defaultedgetype="directed" mode="static" name="test &amp; &lt;graph&gt; &quot;quoted&quot;">
    <attributes mode="static" class="edge">
      <attribute id="3" title="kind" type="string" />
      <attribute id="4" title="hops" type="long" />
    </attributes>
    <attributes mode="static" class="node">
      <attribute id="0" title="score" type="double" />
      <attribute id="1" title="count" type="long" />
      <attribute id="2" title="active" type="boolean" />
    </attributes>
    <nodes>
      <node id="a &amp; b" label="Node &lt;1&gt;">
        <attvalues>
          <attvalue for="0" value="3.5" />
          <attvalue for="1" value="7" />
          <attvalue for="2" value="true" />
        </attvalues>
      </node>
      <node id="c&quot;d" label="Quote &quot;Node&quot;">
        <attvalues>
          <attvalue for="0" value="-1.25" />
          <attvalue for="1" value="0" />
          <attvalue for="2" value="false" />
        </attvalues>
      </node>
      <node id="iso_node" label="Isolated">
        <attvalues>
          <attvalue for="0" value="0.0" />
          <attvalue for="1" value="1" />
          <attvalue for="2" value="true" />
        </attvalues>
      </node>
    </nodes>
    <edges>
      <edge source="a &amp; b" target="c&quot;d" id="0" weight="2.5">
        <attvalues>
          <attvalue for="3" value="strong &amp; fast" />
          <attvalue for="4" value="3" />
        </attvalues>
      </edge>
    </edges>
  </graph>
</gexf>"###;
const SPECIAL_GML: &str = r###"graph [
  directed 1
  name "test &#38; <graph> &#34;quoted&#34;"
  node [
    id 0
    label "a &#38; b"
    score 3.5
    count 7
    active 1
  ]
  node [
    id 1
    label "c&#34;d"
    score -1.25
    count 0
    active 0
  ]
  node [
    id 2
    label "iso_node"
    score 0.0
    count 1
    active 1
  ]
  edge [
    source 0
    target 1
    weight 2.5
    kind "strong &#38; fast"
    hops 3
  ]
]"###;
const SPECIAL_JSON_EDGES: &str = r###"{
  "directed": true,
  "multigraph": false,
  "graph": {
    "name": "test & <graph> \"quoted\""
  },
  "nodes": [
    {
      "label": "Node <1>",
      "score": 3.5,
      "count": 7,
      "active": true,
      "id": "a & b"
    },
    {
      "label": "Quote \"Node\"",
      "score": -1.25,
      "count": 0,
      "active": false,
      "id": "c\"d"
    },
    {
      "label": "Isolated",
      "score": 0.0,
      "count": 1,
      "active": true,
      "id": "iso_node"
    }
  ],
  "edges": [
    {
      "weight": 2.5,
      "kind": "strong & fast",
      "hops": 3,
      "source": "a & b",
      "target": "c\"d"
    }
  ]
}"###;

fn weight_sum(data: &networky_io::GraphData) -> f64 {
    data.edges.iter().map(|e| e.weight.unwrap_or(0.0)).sum()
}

#[test]
fn networkx_35_karate_club_all_formats_parse_and_roundtrip() {
    let g_graphml = read_graphml_str(KARATE_GRAPHML).unwrap();
    let g_gexf = read_gexf_str(KARATE_GEXF).unwrap();
    let g_gml = read_gml_str(KARATE_GML).unwrap();
    let g_pajek = read_pajek_str(KARATE_PAJEK).unwrap();
    let g_adj = read_adjlist_str(KARATE_ADJLIST).unwrap();
    let g_el = read_edgelist_str(KARATE_EDGELIST).unwrap();
    let g_json_links = read_json_nodelink_str(KARATE_JSON_LINKS).unwrap();
    let g_json_edges = read_json_nodelink_str(KARATE_JSON_EDGES).unwrap();
    let g_mtx = read_mtx_str(KARATE_MTX).unwrap();

    for (name, g, check_weight, check_club) in [
        ("graphml", &g_graphml, true, true),
        ("gexf", &g_gexf, true, true),
        ("gml", &g_gml, true, true),
        ("pajek", &g_pajek, true, false),
        ("adjlist", &g_adj, false, false),
        ("edgelist", &g_el, true, false),
        ("json_links", &g_json_links, true, true),
        ("json_edges", &g_json_edges, true, true),
        ("mtx", &g_mtx, true, false),
    ] {
        assert!(!g.directed, "{name}: karate should be undirected");
        assert_eq!(g.nodes.len(), KARATE_NODES, "{name}: node count");
        assert_eq!(g.edges.len(), KARATE_EDGES, "{name}: edge count");
        if check_weight {
            assert!(
                (weight_sum(g) - KARATE_WEIGHT_SUM).abs() < 1e-9,
                "{name}: weight sum mismatch: {} vs {KARATE_WEIGHT_SUM}",
                weight_sum(g)
            );
        }
        if check_club {
            let n0 = g.nodes.iter().find(|n| n.id == "0").unwrap();
            assert_eq!(
                n0.attrs.get("club"),
                Some(&AttrValue::Str("Mr. Hi".to_owned())),
                "{name}: node 0 club attr"
            );
            let n33 = g.nodes.iter().find(|n| n.id == "33").unwrap();
            assert_eq!(
                n33.attrs.get("club"),
                Some(&AttrValue::Str("Officer".to_owned())),
                "{name}: node 33 club attr"
            );
        }
        // Convert directly to Network<String, f64> and verify CSR topology matches.
        let (net, ids) = g.to_weighted_network(1.0).unwrap();
        assert_eq!(ids.len(), KARATE_NODES, "{name}: network ids");
        assert_eq!(net.node_count(), KARATE_NODES, "{name}: network nodes");
        assert_eq!(net.edge_count(), KARATE_EDGES, "{name}: network edges");
    }

    // Verify JSON 3.4 ("links") and 3.5 ("edges") parse to identical GraphData.
    assert_eq!(g_json_links, g_json_edges);
}

#[test]
fn networkx_35_special_characters_and_typed_attrs_fidelity() {
    let g_graphml = read_graphml_str(SPECIAL_GRAPHML).unwrap();
    let g_gexf = read_gexf_str(SPECIAL_GEXF).unwrap();
    let g_gml = read_gml_str(SPECIAL_GML).unwrap();
    let g_json = read_json_nodelink_str(SPECIAL_JSON_EDGES).unwrap();

    for (name, fmt, g, bool_as_int) in [
        ("graphml", Format::GraphMl, &g_graphml, false),
        ("gexf", Format::Gexf, &g_gexf, false),
        ("gml", Format::Gml, &g_gml, true),
        ("json", Format::JsonNodeLink, &g_json, false),
    ] {
        assert!(g.directed, "{name}: directed");
        assert_eq!(g.name.as_deref(), Some("test & <graph> \"quoted\""), "{name}: graph name");
        assert_eq!(g.nodes.len(), 3, "{name}: 3 nodes including isolate");
        assert_eq!(g.edges.len(), 1, "{name}: 1 edge");

        let n_ab = g.nodes.iter().find(|n| n.id == "a & b").expect(name);
        assert_eq!(n_ab.attrs.get("score"), Some(&AttrValue::Float(3.5)), "{name}: score");
        assert_eq!(n_ab.attrs.get("count"), Some(&AttrValue::Int(7)), "{name}: count");
        if bool_as_int {
            assert_eq!(n_ab.attrs.get("active"), Some(&AttrValue::Int(1)), "{name}: active");
        } else {
            assert_eq!(n_ab.attrs.get("active"), Some(&AttrValue::Bool(true)), "{name}: active");
        }

        let n_cd = g.nodes.iter().find(|n| n.id == "c\"d").expect(name);
        assert_eq!(n_cd.attrs.get("score"), Some(&AttrValue::Float(-1.25)), "{name}: score");

        let e = &g.edges[0];
        assert_eq!(e.source, "a & b");
        assert_eq!(e.target, "c\"d");
        assert_eq!(e.weight, Some(2.5));
        assert_eq!(e.attrs.get("kind"), Some(&AttrValue::Str("strong & fast".into())));
        assert_eq!(e.attrs.get("hops"), Some(&AttrValue::Int(3)));

        // Re-serialize and re-parse losslessly.
        let serialized = write_string(fmt, g).unwrap();
        let reparsed = read_str(fmt, &serialized).unwrap();
        assert_eq!(&reparsed, g, "{name}: re-roundtrip mismatch");
    }
}
