/**
 * Preserve fitted bilateral alignment during expression and manual shape edits.
 * The neutral surface is untouched. Recipient displacement is blended toward
 * the reflected donor displacement using fixed native control weights.
 * This affine operator is shared by the live head, lashes and GLB morphs.
 */
export class SymmetricDeformation {
  constructor(model, specification) {
    const {recipients,donors,weights,centerIndices,centerWeights}=specification;
    if(specification.nativeVertexCount!==model.numVertices ||
       recipients.length!==donors.length || donors.length!==weights.length ||
       centerIndices.length!==centerWeights.length)throw new Error('脸部对称数据与模型不匹配');
    const targets=new Set(recipients);
    if(targets.size!==recipients.length || donors.some(i=>targets.has(i)))throw new Error('脸部对称配对不完整');
    for(const id of [...recipients,...donors,...centerIndices])
      if(!Number.isInteger(id)||id<0||id>=model.numVertices)throw new Error('脸部对称顶点超出范围');
    if([...weights,...centerWeights].some(w=>!Number.isFinite(w)||w<0||w>1))throw new Error('脸部对称权重无效');
    this.recipients=Uint32Array.from(recipients);
    this.donors=Uint32Array.from(donors);
    this.weights=Float32Array.from(weights);
    this.centerIndices=Uint32Array.from(centerIndices);
    this.centerWeights=Float32Array.from(centerWeights);
    this.planeXMetres=specification.planeXMetres;
    this.nativeVertexCount=model.numVertices;
    this.renderVertexCount=model.numRenderVertices;
    this.uvSource=model.uvSource;
  }

  apply(positions,neutral) {
    for(let k=0;k<this.recipients.length;k++){
      const i=this.recipients[k]*3,j=this.donors[k]*3,w=this.weights[k];
      positions[i]+=(neutral[i]-(positions[j]-neutral[j])-positions[i])*w;
      positions[i+1]+=(neutral[i+1]+positions[j+1]-neutral[j+1]-positions[i+1])*w;
      positions[i+2]+=(neutral[i+2]+positions[j+2]-neutral[j+2]-positions[i+2])*w;
    }
    for(let k=0;k<this.centerIndices.length;k++){
      const i=this.centerIndices[k]*3;
      positions[i]+=(neutral[i]-positions[i])*this.centerWeights[k];
    }
    // Re-copy UV seam duplicates after modifying native controls.
    if(this.uvSource)for(let v=this.nativeVertexCount;v<this.renderVertexCount;v++){
      const i=v*3,j=this.uvSource[v]*3;
      positions[i]=positions[j];positions[i+1]=positions[j+1];positions[i+2]=positions[j+2];
    }
    return positions;
  }
}
