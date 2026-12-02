import fs from 'node:fs';
import zlib from 'node:zlib';
import {parseContainer, GNMHeadModel} from '../dist/vendor/GNMModel.js';
import {HairGroom} from '../dist/vendor/HairGroom.js';

const output=process.argv[2];
if(!output)throw new Error('Usage: node scripts/export_hair_guides.mjs output.json');
const assets=new URL('../dist/assets/',import.meta.url);
const read=name=>fs.readFileSync(new URL(name,assets));
const buffer=bytes=>bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
const fit=JSON.parse(read('fitted.json'));
const {meta,sections}=parseContainer(buffer(zlib.gunzipSync(read('gnm_head_web.bin.gz'))));
const model=new GNMHeadModel(meta,sections);
const neutral=new Float32Array(buffer(read(fit.verticesFile)));
const {planeXMetres}=JSON.parse(read(fit.faceSymmetryFile));
const groom=new HairGroom(model,neutral,planeXMetres);
groom.fit(neutral);
fs.writeFileSync(output,JSON.stringify(groom.guides.map(g=>g.rest.map(p=>p.toArray()))));
