    // Only propose protocol syntax. Never synthesize a parameter value.
    bool rt8_xml(llama_token id, Sym symbol,int cap) {
        // With several tools, changing group widths changed a later coordinate in a replay.
        // Preserve the original v7 batching in that case, including its existing schema path.
        if (c->fc_tool_schemas.size()!=1) return false;
        if (symbol==Sym::ToolCallStart && first && cap>=4) {
            kind="open";
            // Tokenize separately: '<' and 'function' are separate pieces here.
            return propose("<",cap) && ids.size()==2 && propose("function name=\"",cap,false,true);
        }
        if (symbol!=Sym::Ordinary || c->fc_ns_block!=omni_context::FcBlock::ToolCall) return false;
        const auto piece=common_token_to_piece(c->ctx_llama,id,false);
        const auto &wire=c->fc_ns_tool_wire;
        const std::string begin="<function name=\"";
        const auto clean=[](const std::string &s) {
            return !s.empty() && s.size()<=48 && s.find_first_of("<>\"&\r\n")==std::string::npos;
        };
        // A continuation may land immediately before the unique function name.
        // Verify its actual tokenization too, even on a single-tool schema.
        if (wire=="<function name" && piece=="=\"" && c->fc_tool_schemas.size()==1) {
            const auto &fn=c->fc_tool_schemas.front();
            if (!clean(fn.name) || fn.required.empty() || !clean(fn.required.front()) ||
                fn.params.count(fn.required.front())==0) return false;
            kind="continue";
            return propose(fn.name+"\"><param name=\""+fn.required.front()+"\">",cap);
        }
        if (piece!="</" || wire.size()>2048 || wire.compare(0,begin.size(),begin)!=0) return false;
        auto at=wire.find('"',begin.size());
        if(at==std::string::npos)return false;
        const auto name=wire.substr(begin.size(),at-begin.size());
        if(!clean(name))return false;
        for(const auto &fn:c->fc_tool_schemas) {
            if(fn.name!=name || fn.required.empty() || fn.params.size()!=fn.required.size() ||
               fn.required.size()>8)continue;
            size_t pos=at+2;
            if(wire.compare(at,2,"\">")!=0)return false;
            for(size_t j=0;j<fn.required.size();++j){
                const auto &key=fn.required[j];
                if(!clean(key)||!fn.params.count(key))return false;
                const auto field="<param name=\""+key+"\">";
                if(wire.compare(pos,field.size(),field)!=0)return false;
                pos=wire.find('<',pos+field.size());
                if(pos==std::string::npos) {
                    if(j+1==fn.required.size()){
                        kind="endfield";
                        return propose("param></function>",cap,true);
                    }
                    const auto &next=fn.required[j+1];
                    if(!clean(next)||!fn.params.count(next))return false;
                    kind="nextfield";
                    return propose("param><param name=\""+next+"\">",cap);
                }
                if(wire.compare(pos,8,"</param>")!=0)return false;
                pos+=8;
            }
        }
        return false;
    }

    // Isolated experiment for repeated whitespace-only blocks. Not used on tools.
    // Every row is constrained-sampled, and a miss restores the recurrent state.
    bool rt8_repeat(llama_token id,Sym symbol,int cap) {
        if(symbol!=Sym::ThinkStart || !c->fc_tool_schemas.empty() || cap<6 ||
           c->fc_ns_block!=omni_context::FcBlock::None)return false;
        auto &h=c->fc_history;
        const auto n=h.size();
        const auto end=omni::fc::token_id(c->fc_token_ids,Sym::ThinkEnd);
        if(n<9 || end<0 || !fc_symbol_is_ordinary(c,h[n-2]))return false;
        for(size_t k=3;k<=9;k+=3)
            if(h[n-k]!=id || h[n-k+1]!=h[n-2] || h[n-k+2]!=end)return false;
        const auto piece=common_token_to_piece(c->ctx_llama,h[n-2],false);
        if(piece.empty() || piece.find_first_not_of(" \r\n\t")!=std::string::npos)return false;
        kind="spaces";
        ids.clear();kinds.clear();
        for(int j=0;j+3<=cap;j+=3){
            ids.insert(ids.end(),{id,h[n-2],end});
            kinds.insert(kinds.end(),{Sym::ThinkStart,Sym::Ordinary,Sym::ThinkEnd});
        }
        return true;
    }
