import {Image as ImageIcon,Table2,Plus,Trash2} from 'lucide-react'
import type {DigitalDraft,DigitalTable} from './api'

type Box={x:number;y:number;w:number;h:number}
type Props={draft:DigitalDraft;sourceUrl:string;disabled:boolean;onChange:(draft:DigitalDraft)=>void;onError:(message:string)=>void}
const figureNames:Record<string,string>={photo:'Photo',diagram:'Schéma',chart:'Graphique',logo:'Logo',drawing:'Dessin',other:'Illustration'}
function appendBox(draft:DigitalDraft,w:number,h:number){
 const bottom=Math.max(draft.width*.055,...draft.lines.map(l=>l.y+l.h),...(draft.tables||[]).map(t=>t.y+t.h),...(draft.figures||[]).map(f=>f.y+f.h))
 const y=bottom+draft.width*.025
 const height=Math.max(draft.height,Math.ceil(y+h+draft.width*.065))
 if(height>8000)throw new Error('La page est trop dense pour cet ajout. Traitez le document en plusieurs images.')
 return {box:{x:(draft.width-w)/2,y,w,h},height}
}
export default function StructureEditor({draft,disabled,onChange,onError}:Props){

 const tables=draft.tables||[],figures=draft.figures||[]
 function patchTable(t:DigitalTable,changes:Partial<DigitalTable>){
  const updated={...t,...changes}
  updated.merges=(updated.merges||[]).filter(m=>m.row+m.rowspan<=updated.rows.length&&m.col+m.colspan<=updated.column_weights.length)
  onChange({...draft,tables:tables.map(v=>v.id===t.id?updated:v)})
 }
 function addTable(){
  if(tables.length>=30)return
  try{
   const w=draft.width*.87,h=draft.width*.14
   const {box,height}=appendBox(draft,w,h)
   const table:DigitalTable={...box,id:crypto.randomUUID(),rows:[['',''],['','']],column_weights:[1,1],row_weights:[1,1],header_rows:1,uncertain:true}
   onChange({...draft,height,tables:[...tables,table],review_required:true})
  }catch(e){onError(String(e))}
 }
 return <section className="structure-panel">
  <div className="structure-head"><div><h3>Tableaux et illustrations</h3><p>Cellules Word et formes vectorielles.</p></div></div>
  <div className="structure-actions">
   <button className="secondary" onClick={addTable} disabled={disabled||tables.length>=30}><Plus size={15}/> Ajouter un tableau</button>
  </div>
  {tables.map((t,ti)=><div className="structure-card" key={t.id}>
   <div className="structure-head"><strong><Table2 size={15}/> {t.layout==='branches'?'Schéma à branches':'Tableau'} {ti+1} · {t.rows.length} × {t.column_weights.length}</strong><button className="icon-btn" aria-label={'Supprimer tableau '+(ti+1)} disabled={disabled} onClick={()=>onChange({...draft,tables:tables.filter(v=>v.id!==t.id)})}><Trash2 size={15}/></button></div>
   <div className="structure-table-scroll"><table className="structure-table"><tbody>{t.rows.map((row,ri)=><tr key={ri} className={ri<t.header_rows?'structure-table-header':''}>{row.map((cell,ci)=>(t.merges||[]).some(m=>ri>=m.row&&ri<m.row+m.rowspan&&ci>=m.col&&ci<m.col+m.colspan&&(ri!==m.row||ci!==m.col))?null:<td key={ci} rowSpan={(t.merges||[]).find(m=>m.row===ri&&m.col===ci)?.rowspan||1} colSpan={(t.merges||[]).find(m=>m.row===ri&&m.col===ci)?.colspan||1}><textarea aria-label={'Tableau '+(ti+1)+', ligne '+(ri+1)+', cellule '+(ci+1)} value={cell} disabled={disabled} rows={2} maxLength={3000} onChange={e=>patchTable(t,{rows:t.rows.map((r,i)=>i===ri?r.map((c,j)=>j===ci?e.target.value:c):r)})}/></td>)}</tr>)}</tbody></table></div>
   <div className="structure-actions">
    {!!t.merges?.length&&<button className="secondary" disabled={disabled} onClick={()=>patchTable(t,{merges:[]})}>Séparer les cellules fusionnées</button>}
    {t.rows.length===2&&<label>Disposition <select value={t.layout||'grid'} disabled={disabled} onChange={e=>patchTable(t,{layout:e.target.value as 'grid'|'branches'})}><option value="grid">Tableau</option><option value="branches">Schéma à branches</option></select></label>}
    <button className="secondary" disabled={disabled||t.rows.length>=100||(t.rows.length+1)*t.column_weights.length>1200} onClick={()=>patchTable(t,{rows:[...t.rows,Array(t.column_weights.length).fill('')],row_weights:[...t.row_weights,Math.min(...t.row_weights)]})}>+ Ligne</button>
    <button className="secondary" disabled={disabled||t.column_weights.length>=24||(t.column_weights.length+1)*t.rows.length>1200} onClick={()=>patchTable(t,{rows:t.rows.map(r=>[...r,'']),column_weights:[...t.column_weights,Math.min(...t.column_weights)]})}>+ Colonne</button>
    <button className="secondary" disabled={disabled||t.rows.length<=1} onClick={()=>patchTable(t,{rows:t.rows.slice(0,-1),row_weights:t.row_weights.slice(0,-1),header_rows:Math.min(t.header_rows,t.rows.length-1)})}>− Ligne</button>
    <button className="secondary" disabled={disabled||t.column_weights.length<=1} onClick={()=>patchTable(t,{rows:t.rows.map(r=>r.slice(0,-1)),column_weights:t.column_weights.slice(0,-1)})}>− Colonne</button>
    <label><input type="checkbox" checked={t.header_rows>0} disabled={disabled} onChange={e=>patchTable(t,{header_rows:e.target.checked?1:0})}/> En-tête</label>
   </div>
  </div>)}
  {figures.map((f,fi)=><div className="structure-card" key={f.id}>
   <div className="structure-head"><strong><ImageIcon size={15}/> {figureNames[f.kind]||'Illustration'} {fi+1}</strong><button className="icon-btn" disabled={disabled} aria-label={'Supprimer illustration '+(fi+1)} onClick={()=>onChange({...draft,figures:figures.filter(v=>v.id!==f.id)})}><Trash2 size={15}/></button></div>
   {f.shapes.map((shape,i)=><label key={i}>{shape.kind} <input type="color" value={shape.color} disabled={disabled} onChange={e=>onChange({...draft,figures:figures.map(v=>v.id===f.id?{...v,shapes:v.shapes.map((s,j)=>i===j?{...s,color:e.target.value}:s)}:v)})}/>{!['line','arrow'].includes(shape.kind)&&<input value={shape.label} maxLength={160} disabled={disabled} onChange={e=>onChange({...draft,figures:figures.map(v=>v.id===f.id?{...v,shapes:v.shapes.map((s,j)=>i===j?{...s,label:e.target.value}:s)}:v)})}/>}</label>)}
  </div>)}
  {!tables.length&&!figures.length&&<p className="hint">Aucun tableau ou graphique reconnu. Vérifiez la source.</p>}
 </section>
}